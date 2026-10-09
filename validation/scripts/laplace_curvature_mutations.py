#!/usr/bin/env python3
"""Issue #271: each plausible wrong implementation of the conditional-Hessian audit, applied in
turn, against the tests meant to catch it.

A test that still passes under the wrong implementation it targets proves nothing
(`validation/README.md`). This script substitutes one wrong line at a time into the working tree,
runs the tests named for it, records whether any failed, and restores the file. A substitution
whose anchor is not found exactly once is an error, not a skipped row: the source moved and the
mutation has to follow it.

Usage: laplace_curvature_mutations.py ROOT
Writes ROOT/validation/laplace_curvature/reports/mutations.json; rendered by
`laplace_curvature_evidence.py`. On demand (`just laplace-curvature-mutations`): it rebuilds the
test binaries once per mutation. Run it on a clean build tree and nothing else beside it, since
the sources are wrong while it runs.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation/laplace_curvature/reports/mutations.json"
ENGINE = "crates/mantra-engine/src/prior_whitened_curvature.rs"
PRIOR = "crates/mantra-engine/src/latent_prior.rs"
AUDIT = "crates/mantra-fit/src/conditional_hessian_audit.rs"
TRUST_REGION = "crates/mantra-fit/src/trust_region.rs"
RUN_CONTEXT = "crates/mantra-fit/src/run_context.rs"

KERNEL = ("mantra-engine", ("--lib", "prior_whitened"))
SUBJECT = ("mantra-engine", ("--test", "prior_whitened_curvature"))
LAYOUTS = ("mantra-information", ("--test", "group_chain_population_closure", "--test",
                                  "group_occasion_covariates", "whiten"))
FINDING = ("mantra-fit", ("--lib", "conditional_hessian_audit"))
FITS = ("mantra-fit", ("--test", "conditional_hessian_audit", "--test",
                       "conditional_hessian_audit_structured"))
NAMES = {KERNEL: "kernel unit tests", SUBJECT: "engine subject tests",
         LAYOUTS: "structured layout tests", FINDING: "audit unit tests", FITS: "fit-level tests"}

# (what is wrong, file, the line as it is, the line as it is wrong, the tests that must fail)
MUTATIONS = [
    ("the eigenvalue of the Hessian itself, not of the prior-whitened one", ENGINE,
     "    let inverse_root = prior_lower\n"
     "        .solve_lower_triangular(&factor_inverse.transpose())\n"
     "        .ok_or_else(singular)?;",
     "    let inverse_root = factor_inverse.transpose();", [KERNEL, SUBJECT, FITS]),
    ("the Cholesky factor on the wrong side (`L H L^T`)", ENGINE,
     "    let inverse_root = prior_lower\n"
     "        .solve_lower_triangular(&factor_inverse.transpose())\n"
     "        .ok_or_else(singular)?;",
     "    let inverse_root = prior_lower\n"
     "        .transpose()\n"
     "        .solve_upper_triangular(&factor_inverse.transpose())\n"
     "        .ok_or_else(singular)?;", [KERNEL, SUBJECT]),
    ("the whitened matrix formed and decomposed as it stands, its small end lost to an "
     "ill-conditioned prior", ENGINE,
     "        Ok(factor) => whitened_spectrum_from_factors(&factor, &lower)?,",
     "        Ok(_) => whitened_spectrum_direct(hessian, &lower),", [KERNEL]),
    ("whitened by the prior's standard deviations, its correlations left out", ENGINE,
     "                lower[(next + i, next + j)] = block.covariance_lower[i][j];",
     "                if i == j { lower[(next + i, next + j)] = (0..=i).map(|k| "
     "block.covariance_lower[i][k].powi(2)).sum::<f64>().sqrt(); }", [KERNEL, SUBJECT]),
    ("a random effect held at zero kept in the audited Hessian", ENGINE,
     "    let hessian = reduced_matrix(&carrier.hessian, &held_zero);",
     "    let hessian = carrier.hessian.clone();", [SUBJECT]),
    ("a mixture audited at its most probable class only", ENGINE,
     "            let Some(mixture) = &subject_evaluation.mixture else {",
     "            let Some(mixture) = &subject_evaluation.mixture.as_ref().filter(|_| false) else {",
     [FITS]),
    ("every mixture class audited under the plan no class is bound in", ENGINE,
     "                        Ok(plan) => single_level_block(\n                            &plan,",
     "                        Ok(_plan) => single_level_block(\n                            model,",
     [FITS]),
    ("a group chain's hub whitened tier by tier, not at each instance's own offset", ENGINE,
     "    instances.sort_unstable();",
     "    instances.sort_by_key(|(_, tier)| *tier); let mut at = 0; for instance in &mut instances "
     "{ instance.0 = at; at += model.group_chain[instance.1].group_effect_ids.len(); }", [LAYOUTS]),
    ("an occasion block whitened by `Omega` on every tier", PRIOR,
     "                covariance_lower: self.pi_lower.clone(),",
     "                covariance_lower: self.omega_lower.clone(),", [LAYOUTS]),
    ("a group's members whitened by the group covariance", ENGINE,
     "    let mut prior = group_tier_blocks(model, &[(0, 0)])?;\n    if q > 0 {\n"
     "        let omega_lower = cholesky(&model.omega)?;",
     "    let mut prior = group_tier_blocks(model, &[(0, 0)])?;\n    if q > 0 {\n"
     "        let omega_lower = cholesky(&model.group_chain[0].sigma_group)?;", [LAYOUTS]),
    ("a structured block's log-determinant not taken from the audited matrix", ENGINE,
     "        hessian_log_determinant: cholesky(hessian)\n            .ok()\n"
     "            .map(|lower| logdet_from_cholesky(&lower)),\n"
     "        coordinates: (0..hessian.len()).collect(),",
     "        hessian_log_determinant: Some(0.0),\n"
     "        coordinates: (0..hessian.len()).collect(),", [LAYOUTS, FITS]),
    ("a Hessian that is not positive definite passes the audit", AUDIT,
     "        let finding = if !positive_definite {\n            BlockFinding::NotPositiveDefinite\n"
     "        } else if",
     "        let finding = if !positive_definite {\n            continue;\n        } else if",
     [FINDING]),
    ("a Hessian called indefinite on the sign of an eigenvalue computed through its prior", AUDIT,
     "        let positive_definite = curvature.hessian_log_determinant.is_some();",
     "        let positive_definite = curvature.hessian_log_determinant.is_some() && smallest > 0.0;",
     [FINDING]),
    ("a recomputed Hessian that is not the reported one is audited without saying so", AUDIT,
     "                    > LOG_DETERMINANT_TOLERANCE * reported.abs().max(1.0)",
     "                    > f64::INFINITY * reported.abs().max(1.0)", [FINDING]),
    ("a finding is reported when nothing is flagged", AUDIT,
     "    if flagged.is_empty() && not_audited.is_empty() {\n        return None;\n    }",
     "    if blocks.is_empty() {\n        return None;\n    }", [FINDING, FITS]),
    ("the threshold compared with the largest eigenvalue", AUDIT,
     "        let smallest = curvature.curvature.smallest();\n"
     "        // Whether the Hessian is positive definite",
     "        let smallest = *curvature.curvature.eigenvalues.last().unwrap();\n"
     "        // Whether the Hessian is positive definite", [FINDING]),
    ("blocks at or above the threshold flagged, those under it passed", AUDIT,
     "        } else if smallest < flag_below {",
     "        } else if smallest >= flag_below {", [FINDING, FITS]),
    ("the remedy always points at `--agq-nodes`", AUDIT,
     "        sentences.push(match &context.remedy {",
     "        sentences.push(match &Remedy::AdaptiveQuadrature {", [FINDING, FITS]),
    ("an adaptive-quadrature fit described by the Laplace sentence", AUDIT,
     "        sentences.push(match context.nodes_per_dimension {\n            None =>",
     "        sentences.push(match None::<usize> {\n            None =>", [FINDING, FITS]),
    ("blocks the evaluation failed dropped from the denominator", AUDIT,
     "    let total_blocks = blocks.len() + context.blocks_without_evaluation;",
     "    let total_blocks = blocks.len();", [FINDING, FITS]),
    ("a finding left out of the boundary diagnostics", AUDIT,
     "    if let Some(audit) = &audit {\n        boundary_diagnostics.push(audit.message.clone());\n"
     "    }\n    audit",
     "    audit", [FITS]),
    ("the stop taken whether or not the fit asked for it", AUDIT,
     "    let threshold = config.stopping.conditional_hessian_stop_below?;",
     "    let threshold = config.stopping.conditional_hessian_stop_below.unwrap_or(0.5);",
     [FINDING, FITS]),
    ("the stop on the largest eigenvalue's block", AUDIT,
     "        .min_by(|left, right| {\n            left.1\n                .total_cmp(&right.1)",
     "        .max_by(|left, right| {\n            left.1\n                .total_cmp(&right.1)",
     [FINDING, FITS]),
    ("the trust-region loop never asks for the stop", TRUST_REGION,
     "            crate::conditional_hessian_audit::stop_detail(config, || problem.block_curvatures())",
     "            crate::conditional_hessian_audit::stop_detail(config, Vec::new)", [FITS]),
    ("the line-search loops never ask for the stop", RUN_CONTEXT,
     "            crate::conditional_hessian_audit::stop_detail(self.config, || self.block_curvatures())",
     "            crate::conditional_hessian_audit::stop_detail(self.config, Vec::new)", [FITS]),
]


def run(target):
    crate, arguments = target
    done = subprocess.run(["cargo", "test", "-q", "-p", crate, *arguments], cwd=ROOT,
                          capture_output=True, text=True)
    compiled = "could not compile" not in done.stderr
    return {"tests": NAMES[target], "compiled": compiled, "failed": done.returncode != 0}


def main():
    for target in NAMES:
        if run(target)["failed"]:
            raise SystemExit(f"the {NAMES[target]} fail before any mutation")
    rows = []
    for name, path, old, new, targets in MUTATIONS:
        file = ROOT / path
        original = file.read_text()
        if original.count(old) != 1:
            raise SystemExit(f"`{name}`: its anchor is in {path} {original.count(old)} times")
        file.write_text(original.replace(old, new))
        try:
            outcomes = [run(target) for target in targets]
        finally:
            file.write_text(original)
        if not all(outcome["compiled"] for outcome in outcomes):
            raise SystemExit(f"`{name}` does not compile: it is not a wrong implementation")
        rows.append({"mutation": name, "file": path, "outcomes": outcomes,
                     "caught": any(outcome["failed"] for outcome in outcomes)})
        print(f"{'caught' if rows[-1]['caught'] else 'MISSED'}  {name}", file=sys.stderr)
    head = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip()
    REPORT.write_text(json.dumps({"issue": 271, "head": head, "mutations": rows}, indent=1) + "\n")
    if not all(row["caught"] for row in rows):
        raise SystemExit("a wrong implementation passed its tests")


if __name__ == "__main__":
    main()
