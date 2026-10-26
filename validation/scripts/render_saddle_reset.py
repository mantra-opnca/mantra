#!/usr/bin/env python3
"""Render the saddle-reset study's tables (issue #286) into its README.

Full tier: the generated blocks of the hand-written `validation/saddle_reset/README.md`. Smoke
tier: `README.smoke.md`, the same blocks under the smoke notice. `--check` writes nothing and
fails when the page differs from what the reports render.

    python3 validation/scripts/render_saddle_reset.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, rendered_readme, report_path  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Saddle audits and curvature-guided resets (issue #286)"
FULL_RECIPE = "saddle-reset-full"


def number(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if 1e-3 <= magnitude < 1e5:
        return f"{value:.{digits}g}"
    return f"{value:.{digits - 1}e}"


def point(values):
    return "(" + ", ".join(f"{v:.6g}" for v in values) + ")"


def analytic_block(study):
    rows = []
    for record in study["analytic"]:
        audit = record["saddle_audit"]
        smallest = ", ".join(number(a["smallest_eigenvalue"]) for a in audit["audits"])
        rows.append([
            f"`{record['case']}`",
            f"`{record['function']}`",
            record["run"],
            f"`{audit['outcome']}`",
            f"{audit['resets_attempted']} / {audit['resets_accepted']}",
            smallest,
            point(record["final_point"]),
            number(record["final_value"]),
        ])
    return table(
        ["Case", "Function", "Run", "Outcome", "Resets tried / accepted",
         "Smallest eigenvalue per audit", "Final point", "Final value"],
        ["---", "---", "---", "---", "---:", "---", "---", "---:"],
        rows,
    )


def references_block(study):
    s3 = study["s3"]
    rows = [[
        "tied model (`K = KA = KE`)", number(s3["tied_fit"]["objective"], 10),
        number(s3["tied_fit"]["K"]), number(s3["tied_fit"]["K"]), "yes" if s3["tied_fit"]["converged"] else "no",
    ]]
    for reference in s3["references"]:
        rows.append([
            f"full model from {reference['name']}", number(reference["objective"], 10),
            number(reference["KA"]), number(reference["KE"]), "yes" if reference["converged"] else "no",
        ])
    without = s3["without_audit"]
    rows.append([
        "full model from the tied optimum (S3), no audit", number(without["objective"], 10),
        "= K", "= K", "yes" if without["converged"] else "no",
    ])
    return table(["Fit", "Objective", "KA", "KE", "Converged"],
                 ["---", "---:", "---:", "---:", "---"], rows)


def escapes_block(study):
    rows = []
    for escape in study["s3"]["escapes"]:
        without = escape["without_audit"]
        with_escape = escape["with_escape"]
        audit = with_escape["saddle_audit"]
        accepted = next((t for a in audit["audits"] for t in a["trials"] if t["accepted"]), None)
        rows.append([
            f"`{escape['optimizer']}`",
            f"{number(without['objective'], 8)} ({without['iterations']})",
            f"{number(with_escape['objective'], 10)} ({with_escape['iterations']})",
            "yes" if with_escape["converged"] else "**no**",
            f"`{audit['outcome']}`",
            f"{number(accepted['radius'])}, {number(accepted['actual_decrease'])}" if accepted else "—",
            escape["nearest_reference"],
            number(escape["objective_relative_difference"], 2),
            number(escape["rate_relative_difference"], 2),
            number(escape["prediction_relative_difference"], 2),
        ])
    return table(
        ["Optimizer", "No audit: objective (iterations)", "Escape: objective (iterations)",
         "Converged", "Final audit", "Accepted step: radius, decrease", "Nearest reference",
         "Objective vs reference", "Rates vs reference", "Predictions vs reference"],
        ["---", "---:", "---:", "---", "---", "---:", "---", "---:", "---:", "---:"],
        rows,
    )


def arms_block(study):
    s3 = study["s3"]
    information = s3["information_metric"]["saddle_audit"]
    audit_only = s3["audit_only"]["saddle_audit"]
    rows = [
        ["`--saddle-metric information` (escape)", f"`{information['outcome']}`",
         information["audits"][0]["detail"].split(":")[0], f"{information['resets_attempted']}"],
        ["`--saddle-policy audit`", f"`{audit_only['outcome']}`",
         "point unchanged" if s3["audit_only_point_unchanged"] else "**point moved**",
         f"{audit_only['resets_attempted']}"],
        ["no request (the off path)", "—",
         "byte-identical to a default request, no saddle field" if s3["off_path_identical"] else "**differs**",
         "0"],
        ["escape on 1 thread and on 4", "—",
         "identical results" if s3["threads_identical"] else "**differ**", "—"],
    ]
    return table(["S3 run", "Outcome", "What it shows", "Resets tried"],
                 ["---", "---", "---", "---:"], rows)


def curvature_block(study):
    curvature = study["s3"]["curvature_check"]
    reported = curvature["witness_curvature"]
    rows = [[number(d["step"]), number(d["second_difference"], 8),
             number(abs(d["second_difference"] - reported) / abs(reported), 2)]
            for d in curvature["second_differences"]]
    rows.append(["observed Hessian (the audit)", number(reported, 8), "—"])
    return table(["Step h", "(f(+h) + f(-h) - 2 f(0)) / h^2", "Relative error"],
                 ["---:", "---:", "---:"], rows)


def controls_block(study):
    rows = []
    for control in study["controls"]:
        without = control["without_audit"]
        with_escape = control["with_escape"]
        audit = with_escape["saddle_audit"]
        first = audit["audits"][0] if audit["audits"] else None
        rows.append([
            control["id"],
            control["description"],
            f"{number(without['objective'], 10)} ({'yes' if without['converged'] else 'no'})",
            f"`{audit['outcome']}`",
            f"`{first['classification']}`" if first else "—",
            number(first["smallest_eigenvalue"]) if first else "—",
            f"{audit['resets_attempted']} / {audit['resets_accepted']}",
            "yes" if control["point_unchanged"] else "**no**",
            "yes" if with_escape["converged"] else "no",
        ])
    return table(
        ["Control", "What it is", "Objective (converged), no audit", "Outcome", "Classification",
         "Smallest eigenvalue", "Resets tried / accepted", "Point unchanged", "Converged, escape"],
        ["---", "---", "---:", "---", "---", "---:", "---:", "---", "---"],
        rows,
    )


def checks_block(oracle):
    rows = [[c["check"], json.dumps(c["value"]) if not isinstance(c["value"], float) else number(c["value"], 3),
             str(c["expected"]), "pass" if c["pass"] else "**FAIL**"] for c in oracle["checks"]]
    return table(["Independent check (NumPy, closed forms)", "Value", "Expected", ""],
                 ["---", "---:", "---", "---"], rows)


ARM_LABELS = {
    "no_reset": "no reset",
    "audit_only": "audit only",
    "chart_jitter": "chart jitter restarts",
    "metric_ball": "metric-ball exploration",
    "curvature_escape": "curvature escape",
    "directional_baseline": "NONMEM-inspired directional",
}


def comparison_block(comparison, case_name):
    case = next(c for c in comparison["cases"] if c["case"] == case_name)
    rows = []
    for row in case["summary"]:
        low, high = row["success_interval"]
        rows.append([
            row["stratum"],
            f"`{row['optimizer']}`",
            ARM_LABELS[row["arm"]],
            f"{row['successes']} / {row['runs']}",
            f"{low:.2f}-{high:.2f}",
            f"{row['converged']}",
            f"{row['negative_curvature_remains']}",
            f"{row['resets_accepted']}",
            f"{row['mean_iterations']:.1f}",
            f"{row['mean_objective_evaluations']:.1f} / {row['mean_gradient_evaluations']:.1f} / {row['mean_metric_evaluations']:.1f}",
            f"{row['mean_wall_seconds']:.3f}",
            f"{row['peak_resident_bytes'] / 2**20:.0f}",
        ])
    return table(
        ["Start", "Optimizer", "Arm", "Reached a reference twin", "95% interval (Wilson)",
         "Converged", "Negative curvature left", "Resets accepted", "Mean iterations",
         "Mean objective / gradient / metric evaluations", "Mean seconds", "Peak RSS (MiB)"],
        ["---", "---", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def comparison_references_block(comparison):
    rows = []
    for case in comparison["cases"]:
        for population in case["populations"]:
            references = population["references"]
            best = min(r["objective"] for r in references)
            twins = sorted({tuple(round(v, 4) for v in r["rates"]) for r in references
                            if abs(r["objective"] - best) <= 1e-6 * abs(best)})
            rows.append([
                case["case"],
                str(population["index"]),
                number(population["tied_fit"]["objective"], 8),
                number(best, 10),
                "; ".join("(" + ", ".join(f"{v:g}" for v in twin) + ")" for twin in twins),
            ])
    return table(["Case", "Population", "Tied optimum (the saddle)", "Reference minimum",
                  "Reference rates at it"],
                 ["---", "---:", "---:", "---:", "---"], rows)


def blocks(study, oracle, comparison=None):
    generated = {
        "analytic": analytic_block(study),
        "references": references_block(study),
        "escapes": escapes_block(study),
        "arms": arms_block(study),
        "curvature": curvature_block(study),
        "controls": controls_block(study),
        "checks": checks_block(oracle),
    }
    if comparison is not None:
        generated["comparison-references"] = comparison_references_block(comparison)
        generated["comparison-s3"] = comparison_block(comparison, "s3")
        generated["comparison-ode"] = comparison_block(comparison, "ode")
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "saddle_reset"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    comparison = None
    if args.mode == "full":
        comparison = json.loads((layer / "reports" / "comparison.json").read_text())
    path, text = rendered_readme(layer, args.mode, blocks(study, oracle, comparison), TITLE, FULL_RECIPE)
    if args.check:
        if not path.exists() or path.read_text() != text:
            print(f"{path} is not what its reports render; run without --check", file=sys.stderr)
            return 1
        print(f"{path} matches its reports")
        return 0
    path.write_bytes(text.encode())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
