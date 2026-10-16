#!/usr/bin/env python3
"""Render the reading of validation/stopping_policy/README.md's tables from
`reports/stopping_policy.json` (`just stopping-policy-evidence`, `just validation`; issue #174).

The tables themselves are `plot_stopping_policy.py`'s; this renders the prose under them, with its
counts read from the report, and stops when the report no longer supports a sentence. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_stopping_policy.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402

COMMAND = "python3 validation/scripts/render_stopping_policy.py"
TIMES = {2: "twofold", 3: "threefold", 4: "fourfold", 5: "fivefold"}


def stop(message):
    raise SystemExit(f"stopping_policy: {message}; restate the README's reading of the tables")


def rows(report, group):
    for item in report["groups"]:
        if item["name"] == group:
            return item["rows"]
    stop(f"no group {group}")


def row(report, group, optimizer, rule):
    found = [r for r in rows(report, group) if r["optimizer"] == optimizer and r["rule"] == rule]
    if len(found) != 1:
        stop(f"expected one {group} row for {optimizer} {rule}")
    return found[0]


def reading_block(report):
    plateau = rows(report, "plateau_objective")
    for optimizer in sorted({r["optimizer"] for r in plateau}):
        relative = row(report, "plateau_objective", optimizer, "relative")
        absolute = row(report, "plateau_objective", optimizer, "absolute")
        historical = row(report, "plateau_objective", optimizer, "historical")
        if relative["iterations"] > absolute["iterations"]:
            stop(f"the relative plateau stops later than the absolute one on {optimizer}")
        own = absolute if optimizer == "rtr" else relative
        if (historical["iterations"], historical["objective"]) != (own["iterations"], own["objective"]):
            stop(f"historical no longer matches the family's own form on {optimizer}")

    gate = rows(report, "plateau_step_gate")
    default_gate = row(report, "plateau_step_gate", "rtr", "historical (1e-5)")
    loose = [r for r in gate if r["rule"] in ("1e-1", "none")]
    if not all(r["iterations"] < default_gate["iterations"] and r["ended_on"] == "plateau"
               for r in loose):
        stop("the default step gate no longer stops later than a looser or no gate")
    never = row(report, "plateau_step_gate", "rtr", "0 (never)")
    if never["ended_on"] != "objective's resolution":
        stop("a gate of 0 no longer ends at the objective's resolution")

    default = row(report, "trust_region", "rtr", "default")
    ratio = row(report, "trust_region", "rtr", "acceptance_ratio 0.2")
    capped = row(report, "trust_region", "rtr", "radius_max 0.5")
    if (ratio["iterations"], ratio["objective"]) != (default["iterations"], default["objective"]):
        stop("the acceptance ratio now changes the fit")
    slowdown = capped["iterations"] / default["iterations"]
    times = TIMES.get(round(slowdown)) if abs(slowdown - round(slowdown)) < 1e-9 else None
    slows = (f"slows the fit {times} ({capped['iterations']} iterations against "
             f"{default['iterations']})" if times else
             f"slows the fit from {default['iterations']} iterations to {capped['iterations']}")

    for optimizer in ("natural-gradient", "bfgs", "rbfgs"):
        for rule in ("armijo_backtrack 0.9", "armijo_max_trials 1"):
            item = row(report, "armijo", optimizer, rule)
            if not (item["ended_on"] == "no step found" and item["iterations"] == 1):
                stop(f"{optimizer} {rule} no longer stops after one iteration with no step")
    budget = [row(report, "armijo", name, "armijo_c1 0.9") for name in ("bfgs", "rbfgs")]
    if not all(item["ended_on"] == "budget" and not item["converged"] for item in budget):
        stop("armijo_c1 0.9 now converges on bfgs or rbfgs")
    for name in ("bfgs", "rbfgs"):
        if not row(report, "armijo", name, "default")["converged"]:
            stop(f"{name} no longer converges under the default Armijo constants")

    return (
        "- **Plateau form.** Relative scales the change by `1 + |objective|`, so at a given "
        "tolerance it stops\n"
        "  earlier where the objective is large and, on this fixture, never later. `historical` is "
        "each family's\n"
        "  own form, so it matches `absolute` for `rtr` and `relative` for the others; the "
        "comparator, sign\n"
        "  convention and gradient norm of each family stay its own "
        "(`docs/extending-optimizers.md`).\n"
        "- **Step gate.** The plateau needs a short accepted step. With the default gate `rtr` here "
        "stops on the\n"
        f"  plateau after {default_gate['iterations']} iterations, where a looser or no gate stops "
        f"it after {max(r['iterations'] for r in loose)}. A gate of `0` can never be met, so the "
        "plateau\n"
        "  never stops the fit. It ends instead at the objective's resolution (issue #34): with no "
        "step left\n"
        "  that the objective can tell apart from its own error, under the same gradient bound the "
        "plateau is\n"
        "  held to, which these configs make vacuous. Before that stop it ran to its budget.\n"
        "- **Acceptance ratio.** On this fixture every accepted step already agrees with the model "
        "far above\n"
        "  the ratios a declared value may take (`[0, 0.25)`), so the ratio changes nothing here; "
        "the unit test\n"
        "  `acceptance_ratio_decides_which_steps_the_trust_region_takes` shows the mechanism on a "
        "problem\n"
        f"  built to have a step with `rho = 0.1`. The radius cap, by contrast, {slows}.\n"
        "- **Armijo.** `armijo_backtrack` 0.9 and `armijo_max_trials` 1 cannot reach an acceptable "
        "step from an\n"
        "  initial step of 100, so the fit stops after one iteration with no step taken; "
        "`armijo_c1` 0.9 accepts\n"
        "  shorter steps and, on `bfgs` and `rbfgs`, does not converge within the budget."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "stopping_policy"
    report = json.loads((layer / "reports" / "stopping_policy.json").read_text())
    render(layer / "README.md", {"reading": reading_block(report)}, args.check, COMMAND)


if __name__ == "__main__":
    main()
