#!/usr/bin/env python3
"""Render the uncertainty-failure study's tables (issue #106) into its README.

Full tier: the generated blocks of the hand-written `validation/uncertainty_failure/README.md`.
Smoke tier: `README.smoke.md`, the same blocks under the smoke notice. `--check` writes nothing
and fails when the page differs from what the report renders.

    python3 validation/scripts/render_uncertainty_failure.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import _stamped, add_mode_argument, readme_path, report_path, smoke_notice  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Uncertainty that cannot be estimated (issue #106)"
FULL_RECIPE = "uncertainty-failure-full"
METHODS = {
    "geometry_full_observed_laplace_hessian": "geometry, full observed Laplace Hessian",
    "geometry_expected_block_product_information": "geometry, expected block-product information",
    "sir_fitted_block_covariance": "SIR from the fitted block covariance",
    "sir_full_observed_geometry": "SIR from the full observed geometry",
    "sir_expected_product_geometry": "SIR from the expected-product geometry",
}


def number(value, digits=3):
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


def loadings(spectrum, direction):
    terms = sorted(
        ((v, name) for v, name in zip(direction["vector"], spectrum["parameters"]) if abs(v) >= 0.1),
        key=lambda term: -abs(term[0]),
    )
    sign = 1.0 if not terms or terms[0][0] > 0 else -1.0
    return ", ".join(f"{sign * v:+.3f} `{name}`" for v, name in terms)


def outcomes_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for name, label in METHODS.items():
            method = scenario["methods"][name]
            if "metric_spectrum" not in method:
                rows.append([scenario["id"], label, "**unavailable**", "—", "—", "—",
                             method.get("error", ""), "—"])
                continue
            spectrum = method["metric_spectrum"]
            draws = method.get("draws") or {}
            sir = method.get("sir")
            if sir:
                counts = sir["candidate_counts"]
                failed = counts["evaluation_failed"] + counts["outside_declared_domain"]
                samples = f"{failed} / {counts['requested']} candidates"
            else:
                samples = f"{draws.get('failed', 0)} / {draws.get('requested', 0)} draws"
            reasons = ", ".join(f"`{reason}`" for reason in method["unqualified_because"]) or "—"
            rows.append([
                scenario["id"],
                label,
                f"**{method['covariance']}**",
                f"`{spectrum['outcome']}`",
                number(spectrum["effective_relative_ridge"]),
                reasons,
                "—",
                samples,
            ])
    return table(
        ["Scenario", "Method", "Covariance", "Metric before any ridge", "Ridge taken", "Not qualified because",
         "Named failure", "Failed / requested"],
        ["---", "---", "---", "---", "---:", "---", "---", "---:"],
        rows,
    )


def fits_block(study):
    rows = []
    for scenario in study["scenarios"]:
        fit = scenario["fit"]
        flagged = fit.get("conditional_hessian_audit_flagged") or []
        rows.append([
            scenario["id"],
            scenario["title"],
            "yes" if fit["converged"] else "**no**",
            f"{fit['objective']:.4f}",
            str(fit["iterations"]),
            f"{fit['evaluated_subjects']} / {fit['total_subjects']}",
            str(len(fit["boundary_diagnostics"])),
            ", ".join(f"`{f['block']}` ({f['smallest_prior_whitened_eigenvalue']:.4f})" for f in flagged) or "—",
        ])
    return table(
        ["Scenario", "What it is", "Converged", "Objective", "Iterations", "Subjects evaluated",
         "Boundary diagnostics", "Conditional-Hessian audit"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def spectra_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for name in ("geometry_full_observed_laplace_hessian", "geometry_expected_block_product_information",
                     "sir_fitted_block_covariance"):
            method = scenario["methods"][name]
            if "metric_spectrum" not in method:
                continue
            spectrum = method["metric_spectrum"]
            directions = spectrum["directions"]
            reference = directions[0].get("reference_eigenvalue")
            rows.append([
                scenario["id"],
                spectrum["operator"],
                number(directions[0]["eigenvalue"], 4),
                "—" if reference is None else number(reference, 4),
                number(directions[-1]["eigenvalue"], 4),
                number(spectrum["rank_tolerance"]),
                f"{spectrum['positive']} / {spectrum['negative']} / {spectrum['numerically_zero']}"
                + (f" / {spectrum['indeterminate']}" if spectrum.get("indeterminate") else ""),
                number(spectrum["condition_number"]),
                "yes" if spectrum["factors_unregularized"] else "no",
                loadings(spectrum, directions[0]),
            ])
    return table(
        ["Scenario", "Metric", "Smallest eigenvalue", "Its reference", "Largest", "Rank tolerance",
         "+ / − / 0", "Condition", "Factors unregularized", "Weakest direction (chart units)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---"],
        rows,
    )


def checks_block(oracle):
    kinds = {}
    for check in oracle["checks"]:
        text = check["check"]
        kind = text.split(": ", 1)[1] if ": " in text else text
        kind = kind.split(" (", 1)[0].strip()
        entry = kinds.setdefault(kind, [0, 0])
        entry[0] += 1
        entry[1] += int(check["pass"])
    rows = [[kind, f"{passed} / {total}"] for kind, (total, passed) in kinds.items()]
    return table(["Independent check (NumPy, no mantra code)", "Pass"], ["---", "---:"], rows)


def profile_block(oracle):
    rows = []
    for check in oracle["checks"]:
        if check["check"].startswith(("S0: ", "S1: ", "S2: ", "S3: ", "S4: ")):
            rows.append([check["check"], number(check["value"]) if not isinstance(check["value"], bool)
                         else ("yes" if check["value"] else "no"), str(check["bound"]),
                         "pass" if check["pass"] else "**FAIL**"])
    return table(["Objective-profile check", "Value", "Expected", ""], ["---", "---:", "---:", "---"], rows)


def symmetric_start_block(study):
    s3 = next((s for s in study["scenarios"] if s["id"] == "S3"), None)
    runs = s3 and s3["construction"].get("from_the_symmetric_package_start")
    if not runs:
        return "Not run in this tier (the full tier records it)."
    rows = [[f"`{run['optimizer']}`", "yes" if run["converged"] else "no", f"{run['objective']:.4f}",
             number(run["KA"], 4), number(run["KE"], 4)] for run in runs]
    tied = s3["construction"]["tied_fit"]
    rows.append(["tied model (`K = KA = KE`), `rtr`", "yes" if tied["converged"] else "no",
                 f"{tied['objective']:.4f}", number(tied["estimates"]["K"], 4), number(tied["estimates"]["K"], 4)])
    rows.append(["S3: full model from the tied optimum, `rtr`", "yes" if s3["fit"]["converged"] else "no",
                 f"{s3['fit']['objective']:.4f}", number(s3["fit"]["estimates"]["KA"], 4),
                 number(s3["fit"]["estimates"]["KE"], 4)])
    return table(["Fit", "Converged", "Objective", "KA", "KE"], ["---", "---", "---:", "---:", "---:"], rows)


def short_e(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def null_cutoff_block(study):
    s1 = next(s for s in study["scenarios"] if s["id"] == "S1")
    spectrum = s1["methods"]["geometry_full_observed_laplace_hessian"]["metric_spectrum"]
    eigenvalues = [d["eigenvalue"] for d in spectrum["directions"]]
    accuracy = spectrum["accuracy"]
    return f"""- **The null cutoff** is `1e-10` of the largest eigenvalue's magnitude. That is the convention the
  repository already states for a null direction of an information operator (`mantra-geometry`'s
  default `rank_relative_tolerance`, `mantra-identifiability`'s default null cutoff). The
  matrix-rank convention `n eps max |lambda|` was tried first and is wrong here.
- **An observed Hessian is measured against a reference** (issue #297). Read at the fitted point it
  carries two errors of its own: its conditional modes are solved to `eta_tolerance`, and the fit
  stops with a gradient left, which a null that is curved in the chart turns into curvature along it.
  Each put S1's exact null at about `6e-10` of the largest eigenvalue, six times the cutoff, with a
  sign that differed between macOS and Windows. The reference is the same operator with its modes
  solved to `{short_e(accuracy["reference_eta_tolerance"])}`, read where `{accuracy["stationary_steps"]}` Newton steps over its informed directions
  took the gradient from `{short_e(accuracy["fitted_gradient_norm"])}` to `{short_e(accuracy["reference_gradient_norm"])}` (chart units). A step is taken only where its predicted decrease is
  within the objective's own evaluation error at the fitted point (`{short_e(accuracy["objective_evaluation_error"])}` here, what polishing the modes
  moves it by): a correction the fit could not have resolved, never a descent it stopped short of
  (S2's variance drifting to its boundary, S4's unconverged fit). A direction is classified by
  the reference's value along it, and one the reference resolves while the metric is no closer to
  it than it is to zero is `indeterminate` and unqualifies the report. Here the metric puts the null
  at `{short_e(min(eigenvalues))}` and the reference at `{short_e(spectrum["directions"][0]["reference_eigenvalue"])}`, against a largest eigenvalue of
  `{short_e(max(eigenvalues))}`: rank-deficient, whatever sign the evaluation gave it. An expected
  information has no mode search at the fitted point and no gradient term, and is classified as it is."""


def blocks(study, oracle, mode="full"):
    extra = {"null-cutoff": null_cutoff_block(study)} if mode == "full" else {}
    return {
        **extra,
        "fits": fits_block(study),
        "outcomes": outcomes_block(study),
        "spectra": spectra_block(study),
        "profiles": profile_block(oracle),
        "checks": checks_block(oracle),
        "symmetric-start": symmetric_start_block(study),
    }


def render(layer, mode, generated):
    wrapped = {
        name: f"<!-- {name}:start -->\n{body.strip(chr(10))}\n<!-- {name}:end -->"
        for name, body in generated.items()
    }
    path = readme_path(layer, mode)
    if mode == "smoke":
        text = f"# {TITLE}\n\n{smoke_notice(FULL_RECIPE)}\n" + "\n\n".join(wrapped.values()) + "\n"
    else:
        text = path.read_text()
        for name, block in wrapped.items():
            pattern = re.compile(rf"<!-- {re.escape(name)}:start -->.*<!-- {re.escape(name)}:end -->", re.S)
            if not pattern.search(text):
                raise SystemExit(f"{path}: missing the {name}:start/end markers")
            text = pattern.sub(lambda _m, block=block: block, text)
    return path, _stamped(text, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "uncertainty_failure"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    path, text = render(layer, args.mode, blocks(study, oracle, args.mode))
    if args.check:
        if not path.exists() or path.read_text() != text:
            print(f"{path} is not what its report renders; run without --check", file=sys.stderr)
            return 1
        print(f"{path} matches its report")
        return 0
    path.write_bytes(text.encode())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
