#!/usr/bin/env python3
"""Renders the G1 calibration ladder dashboard (Issue #10): one forest-plot panel per tier showing
per-parameter relative bias (mean +/- Monte Carlo SE across replicates) and observed 95%
coverage, plus a second, dedicated panel for Tier 6 plotting the Laplace-vs-quadrature error
against replicate index (the "Laplace-approximation failure map" from spec section 7.10). Tier 6
gets both panels: the same bias/coverage forest plot every other tier gets (its per-parameter
numbers are real since issue #133's `Rtr` switch and #161's quadrature-oracle fix, even though
they're a reported regression guard rather than a hard-gated accuracy claim — see
`validation/calibration_ladder/README.md`), plus the failure-map panel no other tier has, since
that diagnostic is Tier 6's own dedicated gate (`tier6_laplace_failure_map_nondegenerate`).

Reads only the checked-in `calibration_ladder_<mode>.json` report; hand-rolls SVG (no
matplotlib dependency) following `plot_simple_diagnostics.py`'s dark-theme convention.
"""

import json
import math
import pathlib
import sys

BACKGROUND = "#0b1020"
PANEL_BG = "#131a2e"
GRID = "#27314f"
TEXT = "#c9d3f0"
MUTED = "#7c88ad"
ACCENT = "#2dd4bf"
WARN = "#fb923c"
BAD = "#f87171"


def qualifying(tier: dict) -> list[dict]:
    # See verify_calibration_ladder.py's qualifying_records() / issue #114 (resolved): this
    # ladder runs `Rtr` exclusively, not the `NaturalGradient`/`Bfgs`/`Rbfgs` paths #114's
    # convergence-flag fix applies to, so plots all successful replicates rather than filtering
    # on `converged`/`uncertainty_qualified`.
    return [r for r in tier["replicates"] if r.get("status") == "success"]


def bias_summary(tier: dict) -> list[dict]:
    # A parameter whose truth is exactly 0 (e.g. an off-diagonal Omega covariance in a
    # diagonal-truth tier) has an undefined *relative* bias, reported as `null`; excluded here.
    by_parameter: dict[str, list[float]] = {}
    coverage_by_parameter: dict[str, list[bool]] = {}
    for record in qualifying(tier):
        for entry in record.get("per_parameter", []):
            if entry["relative_bias_percent"] is not None:
                by_parameter.setdefault(entry["parameter"], []).append(entry["relative_bias_percent"])
            # Prefer the empirical draw-based coverage (issues #132/#134's fix for Wald-normal
            # under-coverage on boundary-constrained parameters); fall back to the Wald-based field
            # for older reports that predate it.
            covered = entry.get("covered_95_empirical")
            if covered is None:
                covered = entry.get("covered_95")
            if covered is not None:
                coverage_by_parameter.setdefault(entry["parameter"], []).append(covered)
    rows = []
    for parameter, values in sorted(by_parameter.items()):
        if not values:
            continue
        n = len(values)
        mean = sum(values) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / max(n - 1, 1))
        se = sd / math.sqrt(n) if n > 0 else 0.0
        coverage_values = coverage_by_parameter.get(parameter, [])
        coverage = sum(1 for v in coverage_values if v) / len(coverage_values) if coverage_values else None
        rows.append({"parameter": parameter, "mean_bias_percent": mean, "se_bias_percent": se, "n": n, "coverage": coverage})
    return rows


def svg_header(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-monospace, monospace">'
        f'<rect width="{width}" height="{height}" fill="{BACKGROUND}"/>'
    )


def bias_panel(x: int, y: int, width: int, height: int, tier: dict, rows: list[dict]) -> str:
    parts = [f'<g transform="translate({x},{y})">']
    parts.append(f'<rect width="{width}" height="{height}" fill="{PANEL_BG}" rx="8"/>')
    parts.append(
        f'<text x="16" y="24" fill="{TEXT}" font-size="14" font-weight="bold">'
        f'Tier {tier["tier"]}: {tier["name"]} (n={rows[0]["n"] if rows else 0} qualifying replicates)</text>'
    )

    plot_x0, plot_x1 = 140, width - 30
    plot_y0, plot_y1 = 50, height - 20
    max_abs_bias = max([abs(r["mean_bias_percent"]) + r["se_bias_percent"] for r in rows] + [5.0])
    scale = (plot_x1 - plot_x0) / 2.0 / max_abs_bias
    mid_x = (plot_x0 + plot_x1) / 2.0

    parts.append(f'<line x1="{mid_x}" y1="{plot_y0}" x2="{mid_x}" y2="{plot_y1}" stroke="{GRID}"/>')
    parts.append(f'<text x="{mid_x}" y="{plot_y0 - 8}" fill="{MUTED}" font-size="10" text-anchor="middle">0% bias</text>')

    row_height = (plot_y1 - plot_y0) / max(len(rows), 1)
    for i, row in enumerate(rows):
        cy = plot_y0 + row_height * (i + 0.5)
        cx = mid_x + row["mean_bias_percent"] * scale
        half = row["se_bias_percent"] * scale
        color = ACCENT
        if row["coverage"] is not None and abs(row["coverage"] - 0.95) > 0.15:
            color = WARN
        if abs(row["mean_bias_percent"]) > max_abs_bias * 0.6:
            color = BAD
        parts.append(f'<line x1="{cx - half}" y1="{cy}" x2="{cx + half}" y2="{cy}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="{color}"/>')
        coverage_label = f'{row["coverage"] * 100:.0f}% cov' if row["coverage"] is not None else "n/a"
        parts.append(f'<text x="10" y="{cy + 4}" fill="{TEXT}" font-size="11">{row["parameter"]}</text>')
        parts.append(
            f'<text x="{plot_x1 + 5}" y="{cy + 4}" fill="{MUTED}" font-size="10">'
            f'{row["mean_bias_percent"]:+.1f}% ({coverage_label})</text>'
        )
    parts.append("</g>")
    return "".join(parts)


def tier6_failure_map_panel(x: int, y: int, width: int, height: int, tier: dict) -> str:
    errors = [
        (r["replicate"], r["laplace_vs_quadrature_abs_error"])
        for r in tier["replicates"]
        if r.get("status") == "success" and r.get("laplace_vs_quadrature_abs_error") is not None
    ]
    parts = [f'<g transform="translate({x},{y})">']
    parts.append(f'<rect width="{width}" height="{height}" fill="{PANEL_BG}" rx="8"/>')
    parts.append(
        f'<text x="16" y="24" fill="{TEXT}" font-size="14" font-weight="bold">'
        f"Tier 6 Laplace-vs-quadrature error (failure map)</text>"
    )
    if not errors:
        parts.append(f'<text x="16" y="50" fill="{MUTED}" font-size="12">no data</text>')
        parts.append("</g>")
        return "".join(parts)

    plot_x0, plot_x1 = 40, width - 20
    plot_y0, plot_y1 = 50, height - 20
    max_error = max(e for _, e in errors) or 1.0
    n = max(len(errors) - 1, 1)
    parts.append(f'<line x1="{plot_x0}" y1="{plot_y1}" x2="{plot_x1}" y2="{plot_y1}" stroke="{GRID}"/>')
    parts.append(f'<line x1="{plot_x0}" y1="{plot_y0}" x2="{plot_x0}" y2="{plot_y1}" stroke="{GRID}"/>')
    for i, (replicate, error) in enumerate(errors):
        cx = plot_x0 + (plot_x1 - plot_x0) * (i / n)
        cy = plot_y1 - (plot_y1 - plot_y0) * (error / max_error)
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="{WARN}"/>')
    parts.append(f'<text x="{plot_x0}" y="{plot_y1 + 14}" fill="{MUTED}" font-size="10">replicate</text>')
    parts.append(
        f'<text x="{plot_x0}" y="{plot_y0 - 8}" fill="{MUTED}" font-size="10">'
        f"|error| (max {max_error:.3g})</text>"
    )
    parts.append("</g>")
    return "".join(parts)


def main() -> None:
    args = sys.argv[1:]
    root = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
    mode = "full"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]

    reports_dir = root / "validation" / "calibration_ladder" / "reports"
    assets_dir = root / "validation" / "calibration_ladder" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    input_file = reports_dir / f"calibration_ladder_{mode}.json"
    if not input_file.exists():
        print(f"Error: report file {input_file} not found.", file=sys.stderr)
        sys.exit(1)
    report = json.loads(input_file.read_text())

    panel_width = 900
    panel_height = 220
    tiers = report["tiers"]
    # Tier 6 gets two stacked panels (bias/coverage forest plot + failure map); every other tier
    # gets one.
    total_height = panel_height * (len(tiers) + sum(1 for t in tiers if t["tier"] == 6)) + 20

    svg = [svg_header(panel_width + 20, total_height)]
    y = 10
    for tier in tiers:
        rows = bias_summary(tier)
        svg.append(bias_panel(10, y, panel_width, panel_height, tier, rows))
        y += panel_height
        if tier["tier"] == 6:
            svg.append(tier6_failure_map_panel(10, y, panel_width, panel_height, tier))
            y += panel_height
    svg.append("</svg>")

    output_path = assets_dir / f"calibration_ladder_{mode}.svg"
    output_path.write_bytes("".join(svg).encode())
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
