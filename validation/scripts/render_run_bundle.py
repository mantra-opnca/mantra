#!/usr/bin/env python3
"""Render the golden-bundle inventory table of `validation/run-bundle/README.md` from the committed
`golden_bundle/` files (issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_run_bundle.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def inventory_block(bundle):
    load = lambda name: json.loads((bundle / name).read_text())  # noqa: E731
    manifest, events, policy = load("manifest.json"), load("events.json"), load("runtime-policy.json")
    configuration, estimates, request = load("configuration.json"), load("estimates.json"), load("uncertainty-request.json")
    package = json.loads((bundle / "model" / "package.json").read_text())
    subjects = {r["subject"] for r in events["records"] if "subject" in r}
    kinds = {a["name"]: a["kind"] for a in manifest["artifacts"]}
    solver = policy["generic_ode_solver"]
    model_id = package.get("scientific_model", {}).get("id") or package.get("scientific_model", {}).get("model_id", "")
    rows = [
        ["[`golden_bundle/manifest.json`](golden_bundle/manifest.json)", f"`{manifest['schema_version']}`",
         "Root manifest documenting bundle ID, timestamp, toolchain, environment, and SHA-256 inventory."],
        ["[`golden_bundle/model/package.json`](golden_bundle/model/package.json)", "`model_package`",
         f"`{model_id}` model package (`{package['schema_version']}`)."],
        ["[`golden_bundle/events.json`](golden_bundle/events.json)", "`canonical_events`",
         f"{len(events['records'])} records across {len(subjects)} subjects (`{events['schema_version']}`)."],
        ["[`golden_bundle/runtime-policy.json`](golden_bundle/runtime-policy.json)", "`runtime_policy`",
         f"Default execution policy (`laplace_gradient_backend: {policy['laplace_gradient_backend']}`, `generic_ode_solver` with "
         f"`second_order: {solver['second_order']}` and tolerances rtol {solver['tolerances']['rtol']:g}, "
         f"atol {solver['tolerances']['atol']:g})."],
        ["[`golden_bundle/configuration.json`](golden_bundle/configuration.json)", "`fit_configuration`",
         f"FitConfig parameters ({configuration['max_iterations']} iterations, gradient tolerance "
         f"{configuration['gradient_tolerance']:g}, ridge {configuration['metric_ridge']:g})."],
        ["[`golden_bundle/estimates.json`](golden_bundle/estimates.json)", "`fit_estimates`",
         f"Parameter estimates from the `{estimates['optimizer']}` optimizer ({estimates['metric']}); "
         f"{'converged' if estimates['converged'] else 'did not converge'} in {len(estimates['iterations'])} iterations."],
        ["[`golden_bundle/subject-results.json`](golden_bundle/subject-results.json)", "`population_evaluation`",
         "Per-subject evaluations and individual prediction contributions."],
        ["[`golden_bundle/diagnostics.json`](golden_bundle/diagnostics.json)", "`population_diagnostics`",
         "EBEs, eta shrinkage, epsilon shrinkage, and residual diagnostic records."],
        ["[`golden_bundle/uncertainty-request.json`](golden_bundle/uncertainty-request.json)", "`parameter_uncertainty_request`",
         f"The declared uncertainty request the fit ran under (provider `{request['provider']}`, metric operator "
         f"`{request['metric_operator']}`)."],
        ["[`golden_bundle/parameter-uncertainty.json`](golden_bundle/parameter-uncertainty.json)", "`parameter_uncertainty_report`",
         "Parameter uncertainty report for that request."],
    ]
    assert set(kinds.values()) >= {"fit_estimates", "fit_configuration", "parameter_uncertainty_report"}
    return table(["File Path", "Artifact Kind", "Content Description"], ["---", "---", "---"], rows)


def expected_output_block(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    # verify-bundle checks the model package, the events, the runtime policy and every listed artifact
    verified = 3 + len(manifest["artifacts"])
    output = {"valid": True, "bundle_id": manifest["bundle_id"], "verified_files": verified, "errors": []}
    return "```json\n" + json.dumps(output, indent=2) + "\n```"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "run-bundle"
    render(
        layer / "README.md",
        {
            "golden-bundle": inventory_block(layer / "golden_bundle"),
            "verify-output": expected_output_block(layer / "golden_bundle"),
        },
        args.check,
        "python3 validation/scripts/render_run_bundle.py .",
    )


if __name__ == "__main__":
    main()
