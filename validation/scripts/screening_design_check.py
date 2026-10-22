#!/usr/bin/env python3
"""The design checks behind the population screening campaign's declared equivalence classes
(issue #50, the protocol's fifth and ninth amendments).

A scenario's equivalence class is declared by the generator from the design's information at the
truth, before any screening runs, and independently of the policy. This script regenerates those
numbers: for every scenario the amendment added, at every information level of the full tier, on
the first replicate's design, it records

- the pre-fit eta-zero expected FIM's own classification of the fixed-effect directions
  (`mantra identifiability`, `pre_fit_design`, `eta_zero_expected_fim`: the state, and the smallest
  direction's eigenvalue relative to the largest, which decides the disposition class);
- the Omega expected-information block in the log-Cholesky chart (`mantra information --kind
  omega_expected_information_log_cholesky`, the residual parameters held known), as the standard
  error of each effect's log standard deviation with the other Omega coordinates free;
- the Laplace observed Hessian at the truth over every free coordinate (`mantra information --kind
  population_laplace_nll_observed_hessian`, on the replicate's data), as the same standard error
  with every coordinate free (the joint check a variance class is declared by);

and holds each scenario's declaration to its rule: a disposition class where the design's own
assessment finds the peripheral's direction null or weak, a variance class at the information
levels where the joint standard error of the effect's log standard deviation is at least
`VARIANCE_CLASS_LOG_SD_SE` (0.3), a covariate class at the levels where the joint standard error
of the effect's coefficient is at least half the true coefficient (`COEFFICIENT_CLASS_SE_RATIO`,
the effect within two standard errors of none), and a structural class at every level where the
two members are the same law under a change of parameters (a recirculation loop and a peripheral
compartment under linear kinetics and intravenous dosing). For a scenario with a quantification
limit it records the fraction of observation records the design censors. No limit, seed or request
setting is read or changed.

    python3 validation/scripts/screening_design_check.py [ROOT] [--scratch DIR] [--keep-scratch] [--protocol DRAFT]

Writes `validation/population_screening/reports/design_check.json`, stamped with the revision.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = Path("validation") / "population_screening"
SCHEMA = "mantra.population-screening-design-check/v1"
VARIANCE_CLASS_LOG_SD_SE = 0.3
COEFFICIENT_CLASS_SE_RATIO = 0.5
# The scenario, the coordinate its class is declared on, and the rule.
TARGETS = {
    "absorption_truth_transit": {"rule": "none", "effect": None},
    "weak_iiv_ka_near_boundary": {"rule": "variance_log_sd_se", "effect": "ETA_KA"},
    "iiv_v_vs_proportional_sparse": {"rule": "variance_log_sd_se", "effect": "ETA_V"},
    "deep_peripheral_extrapolation": {"rule": "fixed_effect_direction", "effect": None},
    # The ninth amendment's.
    "blq_censored_1cmt": {"rule": "none", "effect": None},
    "covariate_wt_on_cl": {"rule": "coefficient_se", "effect": None, "coefficient": "THETA_WT_CL", "truth": 0.75},
    "covariate_weak_effect": {"rule": "coefficient_se", "effect": None, "coefficient": "THETA_WT_CL", "truth": 0.2},
    "recirculation_vs_peripheral_iv": {"rule": "structural", "effect": None},
    "recirculation_negative_1cmt": {"rule": "none", "effect": None},
    "iov_cl_lumped": {"rule": "none", "effect": None},
    "iov_cl_occasion": {"rule": "none", "effect": None},
    "iiv_vs_iov_sparse": {"rule": "variance_log_sd_se", "effect": "CL_IOV_OCC1"},
}
WEAK_STATES = ("locally_unidentifiable_under_design", "weakly_informed_under_design")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--protocol", default=None, help="a draft protocol in place of the layer's (a design check run before an amendment is written)")
    return parser.parse_args()


def run(cmd, cwd):
    subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)


def identifiability(root, mantra, model, events, request, out):
    run([str(mantra), "identifiability", str(model), str(events), "--request", str(request), "--output", str(out)], root)
    return json.loads(out.read_text())


def information(root, mantra, model, events, kind, out):
    run([str(mantra), "information", str(model), str(events), "--kind", kind, "--output", str(out)], root)
    return json.loads(out.read_text())


def log_sd_se(names, matrix, effects):
    """The standard error of each effect's log standard deviation (the diagonal log-Cholesky
    coordinate of its row) with every other coordinate of `matrix` free, from its inverse; and the
    matrix's smallest eigenvalue."""
    matrix = np.array(matrix, dtype=float)
    eigenvalues = np.linalg.eigvalsh(matrix)
    inverse = np.linalg.inv(matrix)
    out = {}
    for j, name in enumerate(names):
        effect = diagonal_effect(name, effects)
        if effect is not None:
            out[effect] = float(np.sqrt(abs(inverse[j, j])))
    return out, float(eigenvalues[0]), float(eigenvalues[-1])


def coefficient_se(names, matrix, coefficient):
    """The standard error of a fixed coefficient (its own coordinate, the identity chart of a
    real-domain parameter) with every other coordinate of `matrix` free."""
    inverse = np.linalg.inv(np.array(matrix, dtype=float))
    for j, name in enumerate(names):
        if name == coefficient or name.endswith(f"[{coefficient}]") or name.endswith(f"_{coefficient}"):
            return float(np.sqrt(abs(inverse[j, j]))), name
    raise SystemExit(f"no coordinate of {coefficient} among {names}")


def diagonal_effect(name, effects):
    """The effect whose log standard deviation a coordinate is: `omega_cholesky_log_diag[E]` (the
    identifiability block) or `omega_log_cholesky_i_i` (the fitters' chart) by the block's order."""
    if name.startswith("omega_cholesky_log_diag[") and name.endswith("]"):
        return name[len("omega_cholesky_log_diag["):-1]
    if name.startswith("omega_log_cholesky_"):
        i, j = name[len("omega_log_cholesky_"):].split("_")
        if i == j and int(i) < len(effects):
            return effects[int(i)]
    return None


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    protocol = json.loads((Path(args.protocol) if args.protocol else layer / "protocol.json").read_text())
    binary = root / "target" / "release" / "examples" / "population_screening_study"
    mantra = root / "target" / "release" / "mantra"
    for path in (binary, mantra):
        if not path.exists():
            sys.exit(f"{path} is not built")
    scenarios = [s for s in protocol["scenarios"] if s["id"] in TARGETS]
    tier = protocol["tiers"]["full"]
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.mkdtemp(prefix="screening-design-check-"))
    scratch.mkdir(parents=True, exist_ok=True)
    scratch_protocol = json.loads(json.dumps(protocol))
    scratch_protocol["tiers"]["full"] = {"replicates": 1, "information": tier["information"], "scenarios": [s["id"] for s in scenarios]}
    protocol_path = scratch / "protocol.json"
    protocol_path.write_bytes((json.dumps(scratch_protocol, indent=1) + "\n").encode())
    generated = scratch / "generated"
    subprocess.run([str(binary), "--mode", "full", "--protocol", str(protocol_path), "--generate", str(generated)], cwd=root, check=True)
    eta_zero = scratch / "eta_zero.request.json"
    eta_zero.write_bytes((json.dumps({"schema_version": "mantra.identifiability-request/v1alpha1", "mode": "pre_fit_design",
                                    "operator": {"kind": "eta_zero_expected_fim"}})).encode())
    report = {
        "schema_version": SCHEMA,
        "campaign_protocol_amendments": len(protocol.get("amendments", [])),
        "rule": {
            "fixed_effect_direction": "the class is declared where the pre-fit eta-zero expected FIM's own state is locally_unidentifiable_under_design or weakly_informed_under_design at the information level",
            "variance_log_sd_se": f"the class is declared at the information levels where the standard error of the effect's log standard deviation, from the Laplace observed Hessian at the truth over every free coordinate on the first replicate's data, is at least {VARIANCE_CLASS_LOG_SD_SE}",
            "coefficient_se": f"the class is declared at the information levels where the standard error of the covariate effect's coefficient, from the same Hessian, is at least {COEFFICIENT_CLASS_SE_RATIO} of the true coefficient (the effect within two standard errors of none)",
            "structural": "the class is declared at every information level: its members are one law under a change of parameters, whatever the design",
            "operators": ["identifiability pre_fit_design eta_zero_expected_fim", "information omega_expected_information_log_cholesky",
                          "information population_laplace_nll_observed_hessian"],
        },
        "scenarios": [],
    }
    for scenario in scenarios:
        target = TARGETS[scenario["id"]]
        truth_path = generated / f"{scenario['id']}.truth.model.json"
        truth = json.loads(truth_path.read_text())
        effects = [e for block in truth["scientific_model"]["random_effects"] for e in block["effects"]]
        declared = scenario.get("equivalence_class")
        declared_at = None if declared is None else declared.get("declared_at")
        cells = []
        for information in tier["information"]:
            stem = f"{scenario['id']}_{information['subjects']}x{information['samples']}_0"
            events = generated / f"{stem}.events.json"
            fim = identifiability(root, mantra, truth_path, events, eta_zero, scratch / f"{stem}.fim.json")
            point = fim["points"][0]
            eigenvalues = point["spectrum"]["eigenvalues"]
            omega = information_block = information_(root, mantra, truth_path, events, "omega_expected_information_log_cholesky", scratch / f"{stem}.omega.json")
            omega_se, omega_min, _ = log_sd_se(omega["parameters"], omega["values"], effects)
            joint = information_(root, mantra, truth_path, events, "population_laplace_nll_observed_hessian", scratch / f"{stem}.joint.json")
            joint_se, joint_min, joint_max = log_sd_se(joint["parameters"], joint["values"], effects)
            declared_here = declared is not None and (declared_at is None or information in declared_at)
            if target["rule"] == "fixed_effect_direction":
                follows = declared_here == (point["state"] in WEAK_STATES)
            elif target["rule"] == "variance_log_sd_se":
                follows = declared_here == (joint_se[target["effect"]] >= VARIANCE_CLASS_LOG_SD_SE)
            elif target["rule"] == "coefficient_se":
                se, _ = coefficient_se(joint["parameters"], joint["values"], target["coefficient"])
                follows = declared_here == (se >= COEFFICIENT_CLASS_SE_RATIO * abs(target["truth"]))
            elif target["rule"] == "structural":
                follows = declared_here
            else:
                follows = not declared_here
            cells.append({
                "information": information,
                "fixed_effect_fim": {
                    "state": point["state"],
                    "parameters": point["coordinate_labels"],
                    "eigenvalues": eigenvalues,
                    "smallest_relative_eigenvalue": eigenvalues[-1] / eigenvalues[0] if eigenvalues and eigenvalues[0] else None,
                    "directions": [{"eigenvalue": d["eigenvalue"], "class": d["class"], "loadings": d["loadings"]}
                                   for d in point["spectrum"]["directions"]],
                },
                "omega_expected_block": {"log_sd_se": omega_se, "smallest_eigenvalue": omega_min},
                "joint_observed_hessian": {"log_sd_se": joint_se, "smallest_eigenvalue": joint_min, "largest_eigenvalue": joint_max},
                "target_effect": target["effect"],
                "target_joint_log_sd_se": None if target["effect"] is None else joint_se.get(target["effect"]),
                "target_omega_block_log_sd_se": None if target["effect"] is None else omega_se.get(target["effect"]),
                "target_coefficient": target.get("coefficient"),
                "target_coefficient_se": (coefficient_se(joint["parameters"], joint["values"], target["coefficient"])[0]
                                          if target.get("coefficient") else None),
                "censored_fraction": censored_fraction(events),
                "class_declared": declared_here,
                "declaration_follows_rule": follows,
            })
            del information_block
        report["scenarios"].append({
            "id": scenario["id"],
            "rule": target["rule"],
            "effect": target["effect"],
            "equivalence_class": None if declared is None else declared["id"],
            "declared_at": declared_at,
            "cells": cells,
            "declaration_follows_rule": all(c["declaration_follows_rule"] for c in cells),
        })
    evidence_provenance.stamp(report, root)
    output = Path(args.output) if args.output else layer / "reports" / "design_check.json"
    output.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {output.relative_to(root) if output.is_relative_to(root) else output}")
    if not args.keep_scratch and not args.scratch:
        shutil.rmtree(scratch, ignore_errors=True)


def censored_fraction(events):
    records = json.loads(Path(events).read_text())["records"]
    observed = [r for r in records if r["kind"] in ("observation", "censored_observation")]
    censored = sum(1 for r in observed if r["kind"] == "censored_observation")
    return censored / len(observed) if observed else None


def information_(root, mantra, model, events, kind, out):
    return information(root, mantra, model, events, kind, out)


if __name__ == "__main__":
    main()
