#!/usr/bin/env python3
"""Create the basic-model diagnostic SVG and parameter-recovery JSON."""

import json
import math
import pathlib
import sys


ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASIC = ROOT / "validation" / "basic"
FIT = json.loads((BASIC / "reports" / "simple_population_fit.json").read_text())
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

uncertainty = {item["parameter"].lower(): item for item in FIT["uncertainty"]}
recovery = []
for key, label in [("cl", "CL"), ("v", "V"), ("ka", "Ka")]:
    item = uncertainty[key]
    recovery.append(
        {
            "parameter": label,
            "truth": truth[key],
            "estimate": estimate[key],
            "standard_error": item["standard_error"],
            "relative_standard_error_percent": item["relative_standard_error_percent"],
            "relative_bias_percent": 100.0 * (estimate[key] - truth[key]) / truth[key],
            "uncertainty_method": item["chart"],
        }
    )
(BASIC / "reports" / "simple_parameter_recovery.json").write_text(
    json.dumps(
        {
            "fit_converged": FIT["converged"],
            "eta_mode_failures": FIT["population_evaluation"]["failed_subjects"],
            "parameters": recovery,
        },
        indent=2,
    )
    + "\n"
)

W, H = 1200, 760
COLORS = ["#2dd4bf", "#fb923c", "#60a5fa", "#f472b6", "#a78bfa", "#facc15", "#34d399", "#fb7185"]
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    '<rect width="100%" height="100%" rx="18" fill="#0b1020"/>',
    '<text x="48" y="38" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="22" font-weight="700">Built-in one-compartment population validation</text>',
    '<text x="48" y="60" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">Deterministic synthetic observations · fitted population and individual predictions · observed-Hessian RSE</text>',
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
panel(35, 80, 1130, 325, "Individual profiles", "DV points; IPRED lines; eight subjects")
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

# Parameter recovery
panel(815, 425, 350, 300, "Parameter recovery", "Estimate ± SE; labels report RSE")
base_x, base_y, chart_w, chart_h = 875, 495, 250, 170
svg.append(f'<line x1="{base_x}" y1="{base_y+chart_h}" x2="{base_x+chart_w}" y2="{base_y+chart_h}" stroke="#64748b"/>')
for index, item in enumerate(recovery):
    cx = base_x + 42 + index * 84
    scale = chart_h / (1.25 * max(item["truth"], item["estimate"] + item["standard_error"]))
    truth_y = base_y + chart_h - item["truth"] * scale
    estimate_y = base_y + chart_h - item["estimate"] * scale
    se = item["standard_error"] * scale
    svg.append(f'<line x1="{cx-11}" y1="{truth_y:.1f}" x2="{cx+11}" y2="{truth_y:.1f}" stroke="#f8fafc" stroke-width="3"/>')
    svg.append(f'<line x1="{cx}" y1="{estimate_y-se:.1f}" x2="{cx}" y2="{estimate_y+se:.1f}" stroke="#2dd4bf" stroke-width="2"/>')
    svg.append(f'<circle cx="{cx}" cy="{estimate_y:.1f}" r="5" fill="#2dd4bf"/>')
    svg.append(f'<text x="{cx}" y="{base_y+chart_h+20}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="11">{item["parameter"]}</text>')
    svg.append(f'<text x="{cx}" y="{base_y+chart_h+37}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9">RSE {item["relative_standard_error_percent"]:.1f}%</text>')

svg.append('</svg>')
assets = BASIC / "assets"
assets.mkdir(parents=True, exist_ok=True)
(assets / "simple-model-diagnostics.svg").write_text("\n".join(svg) + "\n")
