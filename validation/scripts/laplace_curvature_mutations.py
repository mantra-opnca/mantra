#!/usr/bin/env python3
"""Issues #271, #276 and #283: each plausible wrong implementation of the conditional-Hessian
audit, of the rule that no Laplace term is read from a shifted factor, of a fit's report of a block
whose search stopped short, and of that report in every other reader of a Laplace evaluation,
applied in turn, against the tests meant to catch it.

A test that still passes under the wrong implementation it targets proves nothing
(`validation/README.md`). This script substitutes one wrong line at a time into the working tree,
runs the tests named for it, records whether any failed, and restores the file. A substitution
whose anchor is not found exactly once is an error, not a skipped row: the source moved and the
mutation has to follow it.

Usage: laplace_curvature_mutations.py ROOT [--only TEXT ...]
`--only` (repeatable) runs the mutations of that issue number, or whose description contains the
text, and writes nothing: a development aid, never evidence.
Writes ROOT/validation/laplace_curvature/reports/mutations.json; rendered by
`laplace_curvature_evidence.py`. On demand (`just laplace-curvature-mutations`): it rebuilds the
test binaries once per mutation. Run it on a clean build tree and nothing else beside it, since
the sources are wrong while it runs.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".").resolve()
REPORT = ROOT / "validation/laplace_curvature/reports/mutations.json"
ENGINE = "crates/mantra-engine/src/prior_whitened_curvature.rs"
PRIOR = "crates/mantra-engine/src/latent_prior.rs"
CHAIN_PRIOR = "crates/mantra-engine/src/group_chain_execution.rs"
GROUP_PRIOR = "crates/mantra-engine/src/group_execution.rs"
AUDIT = "crates/mantra-fit/src/conditional_hessian_audit.rs"
TRUST_REGION = "crates/mantra-fit/src/trust_region.rs"
RUN_CONTEXT = "crates/mantra-fit/src/run_context.rs"

KERNEL = ("mantra-engine", ("--lib", "prior_whitened"))
SUBJECT = ("mantra-engine", ("--test", "prior_whitened_curvature"))
LAYOUTS = ("mantra-information", ("--test", "group_chain_population_closure", "--test",
                                  "group_occasion_covariates", "whiten"))
BLOCK_LAYOUT = ("mantra-engine", ("--test", "group_chain_execution", "--test", "group_execution"))
FINDING = ("mantra-fit", ("--lib", "conditional_hessian_audit"))
FITS = ("mantra-fit", ("--test", "conditional_hessian_audit", "--test",
                       "conditional_hessian_audit_structured"))
NAMES = {KERNEL: "kernel unit tests", SUBJECT: "engine subject tests",
         LAYOUTS: "structured layout tests", BLOCK_LAYOUT: "engine block tests",
         FINDING: "audit unit tests", FITS: "fit-level tests"}

# Issue #276.
ARROW = "crates/mantra-engine/src/block_elimination.rs"
DENSE = "crates/mantra-engine/src/occasion_execution.rs"
COMPOSED = "crates/mantra-engine/src/composed_latent_treatment.rs"
ELIMINATION = "crates/mantra-information/src/latent_elimination.rs"
DIFFERENCES = "crates/mantra-information/src/perturbed_plans.rs"
GROUP_CLOSURE = "crates/mantra-information/src/group_population_closure.rs"
# The record, its collector and its wording, shared by every reader since issue #283; the fitters'
# side of it stays in mantra-fit.
RECORD = "crates/mantra-information/src/block_evaluations.rs"
FIT_RECORD = "crates/mantra-fit/src/block_evaluations.rs"
OCCASION_FIT = "crates/mantra-fit/src/occasion_fit.rs"
GROUP_FIT = "crates/mantra-fit/src/group_fit.rs"
JOINT = "crates/mantra-fit/src/joint_simultaneous.rs"

FACTORS = ("mantra-engine", ("--lib", "arrow_matrix"))
TERMS = ("mantra-engine", ("--test", "laplace_term_refusal"))
RECORDED = ("mantra-engine", ("--test", "occasion_dose_paths_golden"))
CLOSURES = ("mantra-information", ("--test", "block_regularization"))
RESOLVES = ("mantra-information", ("--lib", "half_logdet_central_differences"))
ELIMINATED = ("mantra-information", ("--lib", "a_blocks_record_carries_the_shift"))
COLLECTOR = ("mantra-fit", ("--lib", "block_evaluations"))
SHARED_RECORD = ("mantra-information", ("--lib", "block_evaluations"))
STRUCTURED_FITS = ("mantra-fit", ("--test", "block_evaluations"))
STALE = ("mantra-fit", ("--lib", "a_joint_simultaneous_fit_does_not_report_the_fit_before_it"))
NAMES.update({
    FACTORS: "arrow and dense factor tests", TERMS: "engine refusal tests",
    RECORDED: "recorded block-search tests", CLOSURES: "closure tests",
    RESOLVES: "log-determinant difference tests", ELIMINATED: "elimination unit test",
    COLLECTOR: "collector and report unit tests", STRUCTURED_FITS: "four-fitter tests",
    STALE: "stale-collector test", SHARED_RECORD: "shared record unit tests"})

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
     "    let coordinates: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();",
     "    let coordinates: Vec<usize> = (0..q).collect();", [SUBJECT]),
    ("a mixture audited at its most probable class only", ENGINE,
     "            let Some(mixture) = &subject_evaluation.mixture else {",
     "            let Some(mixture) = &subject_evaluation.mixture.as_ref().filter(|_| false) else {",
     [FITS]),
    ("every mixture class audited under the plan no class is bound in", ENGINE,
     "                        Ok(plan) => single_level_block(\n                            &plan,",
     "                        Ok(_plan) => single_level_block(\n                            model,",
     [FITS]),
    # Since issue #280 the audit and the mode search read one prior layout
    # (`group_chain_prior_blocks`, `group_prior_blocks`), so these two are wrong layouts of the
    # block itself and are held by the engine's tests of it as well.
    ("a group chain's hub whitened tier by tier, not at each instance's own offset", CHAIN_PRIOR,
     "    instances.sort_unstable();",
     "    instances.sort_by_key(|(_, tier)| *tier); let mut at = 0; for instance in &mut instances "
     "{ instance.0 = at; at += model.group_chain[instance.1].group_effect_ids.len(); }",
     [LAYOUTS, BLOCK_LAYOUT]),
    ("an occasion block whitened by `Omega` on every tier", PRIOR,
     "                covariance_lower: self.pi_lower.clone(),",
     "                covariance_lower: self.omega_lower.clone(),", [LAYOUTS]),
    ("a group's members whitened by the group covariance", GROUP_PRIOR,
     "        let omega_lower = model.omega_lower()?.to_vec();\n"
     "        for member in 0..members {\n            blocks.push(PriorBlock {\n"
     "                offset: r + member * q,",
     "        let omega_lower = model.sigma_group_lower(0)?.to_vec();\n"
     "        for member in 0..members {\n            blocks.push(PriorBlock {\n"
     "                offset: r + member * q,", [LAYOUTS, BLOCK_LAYOUT]),
    ("a structured block's log-determinant not taken from the audited matrix", ENGINE,
     "        hessian_log_determinant: lower\n"
     "            .map(|lower| logdet_from_cholesky(&lower) - whitening.prior_log_determinant()),",
     "        hessian_log_determinant: lower.map(|_| 0.0),", [LAYOUTS, FITS]),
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


# Issue #276: no Laplace term from a shifted factor, a refused block named, and what a
# structured fit reports of the evaluations it used.
BLOCK_EVALUATION_MUTATIONS = [
    ("the arrow factor reads a Laplace term from a shifted matrix", ARROW,
     "        let Some(factors) = self.factor_damped(hessian, 0.0)? else {",
     "        let Some(factors) = Some(self.factor(hessian)?) else {",
     [FACTORS, TERMS, CLOSURES, STRUCTURED_FITS]),
    ("the dense factor reads a Laplace term from a shifted matrix", DENSE,
     "        let Ok(lower) = mantra_model::cholesky(hessian) else {",
     "        let Ok(lower) = mantra_model::cholesky_with_damping_floor(hessian, &mut 0.0) else {",
     [FACTORS]),
    ("an occasion evaluation reads its Laplace term from a shifted matrix", DENSE,
     "    let search_lower = mantra_model::cholesky(&outcome.carrier.hessian)\n"
     "        .map_err(|_| no_laplace_term(outcome.termination, outcome.iterations))?;",
     "    let search_lower =\n"
     "        mantra_model::cholesky_with_damping_floor(&outcome.carrier.hessian, &mut 0.0)?;",
     [TERMS, CLOSURES, STRUCTURED_FITS]),
    ("the off-mode log-determinant is read from a shifted matrix", DENSE,
     "    let lower = mantra_model::cholesky(&whitened).map_err(|_| {",
     "    let lower = mantra_model::cholesky_with_damping_floor(&whitened, &mut 0.0).map_err(|_| {",
     [TERMS]),
    ("a converged block search with no Laplace term is recorded as one that did not converge",
     COMPOSED,
     "                fallback = Some(if stopped.converged {",
     "                fallback = Some(if false {", [RECORDED]),
    ("a closure that stops on a group does not say which", GROUP_CLOSURE,
     "                .map_err(|error| mantra_engine::occasion_execution::in_block("
     "\"group\", label, error))",
     "                .map_err(|error| error)", [CLOSURES, STRUCTURED_FITS]),
    ("the occasion fitter does not say which subjects failed a trial", OCCASION_FIT,
     "            crate::conditional_hessian_audit::named(&failed, |failure| failure.clone())",
     "            failed.len()", [STRUCTURED_FITS]),
    ("only one side of a log-determinant difference is counted when its search stops short",
     DIFFERENCES,
     "        differences.unconverged += usize::from(!plus.converged) + "
     "usize::from(!minus.converged);",
     "        differences.unconverged += usize::from(!minus.converged);", [RESOLVES, CLOSURES]),
    ("a closure drops the shift its elimination needed", ELIMINATION,
     "            latent_hessian_damping: elimination.damping,",
     "            latent_hessian_damping: 0.0 * elimination.damping,", [ELIMINATED]),
    ("the collector is fed at the start only, never by a trial", TRUST_REGION,
     "        self.evaluations.record(S::blocks(&closure));\n"
     "        Ok((model, candidate_point, closure))",
     "        Ok((model, candidate_point, closure))", [COLLECTOR, STRUCTURED_FITS]),
    ("the collector is not fed at the start", TRUST_REGION,
     "        evaluations.record(S::blocks(&closure));\n"
     "        S::record_modes(&closure, &mut cache);",
     "        S::record_modes(&closure, &mut cache);", [COLLECTOR, STRUCTURED_FITS]),
    ("the occasion fitter counts its closures and not its objective evaluations", OCCASION_FIT,
     "    evaluations.record(of_occasion_evaluation(&evaluation));\n    Ok((objective, evaluation))",
     "    Ok((objective, evaluation))", [STRUCTURED_FITS]),
    ("a search that stopped short is not reported", RECORD,
     "            unconverged: !converged || regularization.logdet_gradient_unconverged > 0,",
     "            unconverged: false,", [SHARED_RECORD, STRUCTURED_FITS]),
    ("a search capped by the declared inexact-inner treatment is reported as stopped short",
     OCCASION_FIT,
     "    let capped_by_declaration = matches!(inner, OccasionInnerTreatment::InexactInner { .. });",
     "    let capped_by_declaration = false;", [STRUCTURED_FITS]),
    ("a block keeps its last damping, not its largest", RECORD,
     "                    tally.largest_damping = tally.largest_damping.max(block.damping);",
     "                    tally.largest_damping = block.damping;", [SHARED_RECORD]),
    ("a fit with nothing to report carries a record", RECORD,
     "    if evaluations.blocks.is_empty() {\n        return None;\n    }",
     "    if evaluations.block_evaluations == 0 {\n        return None;\n    }",
     [SHARED_RECORD, COLLECTOR, STRUCTURED_FITS]),
    ("the record's sentences are left out of the boundary diagnostics", FIT_RECORD,
     "    boundary_diagnostics.extend(record.messages.iter().cloned());",
     "    let _ = &boundary_diagnostics;", [COLLECTOR, STRUCTURED_FITS]),
    ("the record's sentences are added after the audit's finding", GROUP_FIT,
     "    let block_evaluations = crate::block_evaluations::report(\n"
     "        &evaluations,\n"
     "        crate::BlockKind::Group,\n"
     "        current_closure.group_closures.len(),\n"
     "        &<GroupStructure as LatentClosure>::blocks(&current_closure),\n"
     "        &mut boundary_diagnostics,\n"
     "    );\n"
     "    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(",
     "    let mut late = Vec::new();\n"
     "    let block_evaluations = crate::block_evaluations::report(\n"
     "        &evaluations,\n"
     "        crate::BlockKind::Group,\n"
     "        current_closure.group_closures.len(),\n"
     "        &<GroupStructure as LatentClosure>::blocks(&current_closure),\n"
     "        &mut late,\n"
     "    );\n"
     "    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(",
     [STRUCTURED_FITS]),
    ("the joint simultaneous fit does not clear the collectors it reads", JOINT,
     "    crate::clear_closure_cache();\n    // Issue #81 axis 1:",
     "    // Issue #81 axis 1:", [STALE]),
]


# Issue #283: every other reader of a Laplace evaluation names and counts a block whose search
# stopped short, through the shared record.
PIPELINE = "crates/mantra-fit/src/uncertainty_pipeline.rs"
UNCERTAINTY = "crates/mantra-fit/src/uncertainty.rs"
GROUP_FIELD = "crates/mantra-fit/src/geometric_uncertainty_group.rs"
OCCASION_FIELD = "crates/mantra-fit/src/geometric_uncertainty_occasion.rs"
SIR = "crates/mantra-fit/src/sir.rs"
METRIC_BLOCKS = "crates/mantra-fit/src/metric_blocks.rs"
EXPLORE_RUN = "crates/mantra-explore/src/run.rs"
DIRECTIONAL = "crates/mantra-explore/src/directional.rs"
GEOMETRY = "crates/mantra-geometry/src/lib.rs"
MONTE_CARLO = "crates/mantra-information/src/monte_carlo.rs"

DRAW_READERS = ("mantra-fit", ("--test", "block_evaluation_readers"))
QUALIFICATION = ("mantra-fit", ("--lib", "uncertainty_pipeline"))
CHANNEL = ("mantra-fit", ("--lib", "monte_carlo_block_tests"))
EXPLORATIONS = ("mantra-explore", ("--test", "block_evaluations"))
ANALYSES = ("mantra-geometry", ("--test", "block_evaluations"))
REPLICATES = ("mantra-information", ("--test", "monte_carlo_block_evaluations"))
NAMES.update({
    DRAW_READERS: "uncertainty-draw and SIR tests", QUALIFICATION: "qualification unit test",
    CHANNEL: "Monte Carlo metric record test",
    EXPLORATIONS: "exploration tests", ANALYSES: "geometry tests",
    REPLICATES: "Monte Carlo information tests"})

READER_MUTATIONS = [
    ("a draw does not name its blocks", PIPELINE,
     "                    error: None,\n                    unconverged_blocks,\n",
     "                    error: None,\n                    unconverged_blocks: Vec::new(),\n",
     [DRAW_READERS]),
    ("the dOFV summary does not count a draw read at a stopped-short search", PIPELINE,
     "                    unconverged_draws +=\n"
     "                        usize::from(base_unconverged || !unconverged_blocks.is_empty());",
     "                    unconverged_draws += usize::from(base_unconverged && false);",
     [DRAW_READERS]),
    ("a report is qualified with a draw read at a stopped-short search", PIPELINE,
     " && d_ofv.unconverged_draws == 0", "", [DRAW_READERS, QUALIFICATION]),
    ("a quiet draw writes an empty list of blocks", UNCERTAINTY,
     "    #[serde(default, skip_serializing_if = \"Vec::is_empty\")]\n"
     "    pub unconverged_blocks: Vec<String>,\n}",
     "    #[serde(default)]\n    pub unconverged_blocks: Vec<String>,\n}", [DRAW_READERS]),
    ("the group field reads every group's search as converged", GROUP_FIELD,
     "                label,\n                result.converged,\n",
     "                label,\n                true || result.converged,\n",
     [DRAW_READERS, EXPLORATIONS]),
    ("the occasion field drops its subjects' searches", OCCASION_FIELD,
     "            blocks: mantra_information::block_evaluations::of_occasion_evaluation(&evaluation),",
     "            blocks: Vec::new(),", [DRAW_READERS, EXPLORATIONS]),
    ("a closure read for its objective reads every search as converged", RECORD,
     ".map(|$block| BlockEvaluation::of_search($label, $block.converged))",
     ".map(|$block| BlockEvaluation::of_search($label, true || $block.converged))",
     [DRAW_READERS, ANALYSES]),
    ("SIR does not mark a candidate read at a stopped-short search", SIR,
     "    record.unconverged_blocks = evaluation.unconverged_blocks();",
     "    record.unconverged_blocks = Vec::new();", [DRAW_READERS]),
    ("the exploration keeps no evaluation's blocks", EXPLORE_RUN,
     "        if !unconverged.is_empty() {\n            self.stopped",
     "        if false && !unconverged.is_empty() {\n            self.stopped", [EXPLORATIONS]),
    ("a directional profile looks its points up in its own frame", DIRECTIONAL,
     "            to_model: Some(&to_model),", "            to_model: None,", [EXPLORATIONS]),
    ("a probe branch does not name its blocks", GEOMETRY,
     "            unconverged_blocks: evaluation.unconverged_blocks(),",
     "            unconverged_blocks: Vec::new(),", [ANALYSES]),
    ("the geometry record is left out of the diagnostics", GEOMETRY,
     "        diagnostics.extend(mantra_information::block_evaluations::diagnostics(record));\n"
     "        if status == Status::Ok {",
     "        if status == Status::Ok {", [ANALYSES]),
    ("a group-chain replicate is not recorded", MONTE_CARLO,
     "                failed_unit_draws += total_units;\n                continue;\n"
     "            }\n        };\n        blocks.record(closure.block_evaluations());\n",
     "                failed_unit_draws += total_units;\n                continue;\n"
     "            }\n        };\n", [REPLICATES]),
    ("a single-level replicate's subjects are read as converged", RECORD,
     "                unconverged: !subject.converged,", "                unconverged: false,",
     [REPLICATES]),
    ("a fit's Monte Carlo metric record is not summed over its assemblies", METRIC_BLOCKS,
     "            blocks.0.merge_report(record);", "            let _ = record;", [CHANNEL]),
    ("an evaluation known by its names counts as one block", RECORD,
     "        self.block_evaluations += blocks;", "        self.block_evaluations += 1;",
     [SHARED_RECORD, EXPLORATIONS, ANALYSES]),
    ("an exploration's sentence names the fitted point", RECORD,
     "            Self::Exploration => Some(\"the anchor\"),",
     "            Self::Exploration => Some(\"the fitted point\"),", [SHARED_RECORD, EXPLORATIONS]),
]


def run(target):
    crate, arguments = target
    done = subprocess.run(["cargo", "test", "-q", "-p", crate, *arguments], cwd=ROOT,
                          capture_output=True, text=True)
    compiled = "could not compile" not in done.stderr
    return {"tests": NAMES[target], "compiled": compiled, "failed": done.returncode != 0}


def main():
    only = [sys.argv[k + 1] for k, argument in enumerate(sys.argv) if argument == "--only"]
    listed = [(271, *mutation) for mutation in MUTATIONS]
    listed += [(276, *mutation) for mutation in BLOCK_EVALUATION_MUTATIONS]
    listed += [(283, *mutation) for mutation in READER_MUTATIONS]
    if only:
        listed = [mutation for mutation in listed
                  if any(text == str(mutation[0]) or text in mutation[1] for text in only)]
    for target in dict.fromkeys(target for mutation in listed for target in mutation[5]):
        if run(target)["failed"]:
            raise SystemExit(f"the {NAMES[target]} fail before any mutation")
    rows = []
    for issue, name, path, old, new, targets in listed:
        file = ROOT / path
        original = file.read_text()
        if original.count(old) != 1:
            raise SystemExit(f"`{name}`: its anchor is in {path} {original.count(old)} times")
        file.write_bytes(original.replace(old, new).encode())
        try:
            outcomes = [run(target) for target in targets]
        finally:
            file.write_bytes(original.encode())
        if not all(outcome["compiled"] for outcome in outcomes):
            raise SystemExit(f"`{name}` does not compile: it is not a wrong implementation")
        rows.append({"issue": issue, "mutation": name, "file": path, "outcomes": outcomes,
                     "caught": any(outcome["failed"] for outcome in outcomes)})
        print(f"{'caught' if rows[-1]['caught'] else 'MISSED'}  {name}", file=sys.stderr)
    if only:
        missed = [row["mutation"] for row in rows if not row["caught"]]
        raise SystemExit(f"partial run, nothing written; missed: {missed or 'none'}")
    head = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip()
    REPORT.write_bytes((json.dumps({"issue": 271, "issues": [271, 276, 283], "head": head,
                                  "mutations": rows}, indent=1) + "\n").encode())
    if not all(row["caught"] for row in rows):
        raise SystemExit("a wrong implementation passed its tests")


if __name__ == "__main__":
    main()
