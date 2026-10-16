#!/usr/bin/env python3
"""Render the numbers of validation/optimizer_consolidation/README.md that its reports hold
(issue #174), outside the two blocks their own scripts write (`consolidation_invariance.py` writes
the per-group invariance table, `plateau_rule_study.py` the plateau study table).

  latest-note   the cases the latest gate run declares, from `reports/invariance.json`
  whole-issue   the whole of issue #231 against the commit that introduced the harness, from
                `reports/invariance_36bc1432.json` (the run recorded at that commit, kept under its
                own name because the page compares against it; `invariance.json` was overwritten by
                later gate runs)
  plateau-reading  what the plateau study's pairs show, from `reports/plateau_rule_study.json`

A claim the reports no longer support stops the render. `--check` writes nothing and fails when the
page is out of date.

    python3 validation/scripts/render_optimizer_consolidation.py [ROOT] [--check]
"""

import argparse
import fnmatch
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_optimizer_consolidation.py"

# What each declared pattern of the whole-issue run stands for, in the order a case is assigned
# (the first pattern that matches it).
WHOLE_ISSUE = [
    ("*rbfgs*", "R-BFGS: `evaluations.trial` in the iteration trace, and nothing else", "`c1a57233`"),
    ("*rtr-intrinsic*",
     "intrinsic-Hessian RTR: `evaluations.trial` in the iteration trace, and nothing else",
     "`c1a57233`"),
    ("*group*",
     "group, group+occasion and group-chain fits, the uncertainty reports computed at those fits, "
     "and the `fit-group` / `fit-group-occasion` CLI cases: the log-determinant curvature estimate "
     "and the shared plateau rule", "`0fab6436`"),
    ("cli/help/*", "`--help` text: the `optimizers` subcommand and the corrected `fit` flag "
     "descriptions", "`79b7b3d2`, `1e866fb8`"),
    ("cli/fit/unadvertised-alias",
     "a library optimizer spelling the CLI used to reject is now accepted", "`1e866fb8`"),
]


def stop(message):
    raise SystemExit(f"optimizer_consolidation: {message}; restate the README's prose")


def short(revision):
    return f"`{revision[:10]}`"


def latest_block(report):
    if not report["passed"] or report["unexpected_differences"]:
        stop("the latest gate run no longer passes")
    declared = report["expected_differences"]
    patterns = report["expected_patterns"]
    cases = ", ".join(f"`{name}`" for name in declared)
    return (
        f"This run ({short(report['baseline'])} against {short(report['head'])}) declares "
        f"{len(patterns)} pattern{'s' if len(patterns) != 1 else ''} "
        f"({', '.join(f'`{p}`' for p in patterns)}) and "
        f"{len(declared)} case{'s' if len(declared) != 1 else ''} "
        f"{'differ' if len(declared) != 1 else 'differs'}: {cases}. "
        f"Every other one of the {report['cases']} cases is byte-identical."
    )


def whole_issue_block(report):
    if not report["passed"] or report["unexpected_differences"]:
        stop("the whole-issue run no longer passes")
    patterns = [pattern for pattern, _, _ in WHOLE_ISSUE]
    if report["expected_patterns"] != ["*rbfgs*", "*rtr-intrinsic*", "*group*", "cli/help/*",
                                       "cli/fit/unadvertised-alias"]:
        stop("the whole-issue run declares other patterns")
    counts = {pattern: 0 for pattern in patterns}
    for name in report["expected_differences"]:
        for pattern in patterns:
            if fnmatch.fnmatchcase(name, pattern):
                counts[pattern] += 1
                break
        else:
            stop(f"{name} matches none of the whole-issue patterns")
    rows = []
    for pattern, what, commit in WHOLE_ISSUE:
        rows.append([counts[pattern], what, commit])
    # R-BFGS and intrinsic-Hessian RTR are one row on the page.
    merged = [[counts["*rbfgs*"] + counts["*rtr-intrinsic*"],
               f"R-BFGS ({counts['*rbfgs*']}) and intrinsic-Hessian RTR ({counts['*rtr-intrinsic*']}): "
               "`evaluations.trial` in the iteration trace, and nothing else", "`c1a57233`"]]
    merged += rows[2:]
    total = sum(row[0] for row in merged)
    if total != len(report["expected_differences"]):
        stop("the whole-issue rows do not add up to the declared differences")
    head = (
        f"Baseline {short(report['baseline'])} against "
        f"{'a dirty working tree on ' if report['working_tree_dirty'] else ''}"
        f"{short(report['head'])} (`reports/invariance_36bc1432.json`, the run recorded when the "
        f"issue's last stage landed): **{report['identical']} of {report['cases']} cases "
        f"byte-identical**, and the {len(report['expected_differences'])} that differ are every "
        "intentional change at once:"
    )
    return head + "\n\n" + table(["Cases", "What differs", "Commit"], ["---:", "---", "---"], merged)


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def plateau_block(study):
    total = study["total"]
    relative, absolute = total["relative"], total["absolute"]
    suites = study["suites"]
    if total["min_objective_shift"] >= 0 or total["max_objective_shift"] > 0:
        stop("the absolute rule no longer ends every different fit lower")
    recovery = {name: s["summary"] for name, s in suites.items()
                if name.startswith(("tests/", "evidence/")) and "fit_characterization" not in name}
    objective = max(abs(s["min_objective_shift"]) for s in recovery.values())
    coordinate = max(s["max_coordinate_shift"] for s in recovery.values())
    characterization = suites["evidence/fit_characterization (group cases)"]["summary"]
    cli = suites["cli/fit_group_occasion_cli"]["summary"]
    failed = {name: s for name, s in suites.items() if "failed" in s["absolute"]["outcome"]
              and not s["absolute"]["outcome"].endswith(" 0 failed")}
    failing_suites = sorted(failed)
    failed_count = sum(int(s["absolute"]["outcome"].split(",")[1].split()[0]) for s in failed.values())
    if failing_suites != ["tests/group_fit", "tests/group_occasion_fit"]:
        stop(f"the tests that fail under the absolute rule are now {failing_suites}")
    clean = [name for name in ("tests/group_hub_recovery", "tests/group_occasion_recovery",
                               "tests/group_chain_fit", "tests/group_chain_uncertainty")
             if " 0 failed" not in suites[name]["absolute"]["outcome"]]
    if clean:
        stop(f"{clean} no longer pass under the absolute rule")
    lost = relative["converged"] - absolute["converged"]
    if lost <= 0:
        stop("the absolute rule no longer loses convergences")
    more = 100 * (absolute["iterations"] / relative["iterations"] - 1)
    return "\n".join([
        "- **The absolute rule never ends higher.** Every fit that ends at a different point ends "
        "at a lower\n"
        "  objective under it. In the recovery and Monte Carlo suites the difference is small (at "
        f"most\n  `{sci(objective)}` in the objective and `{coordinate:.2f}` in a coordinate); the "
        "large shifts are in the\n"
        "  characterization harness's deliberately loose stopping configurations, where the "
        f"relative rule\n  stops at gradient norms as large as {characterization['relative']['max_gradient_norm_at_stop']:.0f}.",
        "- **It stops at a smaller gradient.** The median gradient norm at stop, over all "
        f"{total['fits']} fits, is\n  `{sci(relative['median_gradient_norm_at_stop'])}` under the "
        f"relative rule and `{sci(absolute['median_gradient_norm_at_stop'])}` under the absolute "
        f"rule; {absolute['stopped_by']['gradient']} fits reach the primary gradient\n"
        f"  tolerance instead of {relative['stopped_by']['gradient']}.",
        "- **A flat direction is where the relative rule stops early.** The "
        f"{cli['fits']} `fit_group_occasion_cli`\n  fits differ by "
        f"`{sci(abs(cli['min_objective_shift']))}` in the objective and by "
        f"{cli['max_coordinate_shift']:.1f} in one coordinate: the same valley issue #246\n"
        "  recorded for the occasion fitter.",
        f"- **It costs iterations.** {more:.0f}% more in total ({relative['iterations']:,} to "
        f"{absolute['iterations']:,}), and {lost} fits that report\n"
        "  convergence under the relative rule exhaust their budget under the absolute rule; none go "
        f"the\n  other way. {failed_count} tests fail under it, each on "
        "`assert!(result.converged)`:\n"
        "  `fit_converges_and_recovers_every_parameter_closer_to_truth_than_the_perturbed_start` in\n"
        "  `group_fit` and in `group_occasion_fit`, `fits_a_group_level_residual_effect_binding`, "
        "and\n  `fits_a_subject_level_residual_effect_binding`. The recovery suites "
        "(`group_hub_recovery`,\n  `group_occasion_recovery`, `group_chain_fit`, "
        "`group_chain_uncertainty`) pass under both rules.",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "optimizer_consolidation"
    reports = layer / "reports"
    latest = json.loads((reports / "invariance.json").read_text())
    whole = json.loads((reports / "invariance_36bc1432.json").read_text())
    study = json.loads((reports / "plateau_rule_study.json").read_text())
    render(
        layer / "README.md",
        {"latest-note": latest_block(latest), "whole-issue": whole_issue_block(whole),
         "plateau-reading": plateau_block(study)},
        args.check,
        COMMAND,
    )


if __name__ == "__main__":
    main()
