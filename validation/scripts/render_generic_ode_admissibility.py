#!/usr/bin/env python3
"""Renders the tables of validation/generic_ode_admissibility/README.md from its report (issue #14).

Every table is a generated block (`<!-- generated:NAME:begin -->`), a function of
`reports/generic_ode_admissibility.json` only; the prose between the blocks is written by hand and
what it states beyond the tables is asserted by `verify_generic_ode_admissibility.py`. `--check`
writes nothing and fails if the README is not what the report renders to; `just validation` runs
it, so the page cannot drift from its report.

Usage: render_generic_ode_admissibility.py [ROOT] [--check] [--report PATH]
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/generic_ode_admissibility")
REPORT = LAYER / "reports" / "generic_ode_admissibility.json"
# The run before the Rosenbrock starting step, kept under its own name and read where the page says so.
BEFORE = LAYER / "reports" / "generic_ode_admissibility_f9665452.json"
METHODS = ["bdf", "auto", "tsit45", "esdirk34", "rodas4", "rodas4_jet"]
SCHEMES = ["mpe", "mprk22", "mpdec3", "mpdec4", "nsfd"]
NOMINAL_ORDER = {"mpe": 1, "mprk22": 2, "mpdec3": 3, "mpdec4": 4, "nsfd": 1}
CONSERVATIVE = ("mpe", "mprk22", "mpdec3", "mpdec4")
ERROR_TARGETS = (1e-3, 1e-5)


def sci(value, digits=1):
    if value is None:
        return ""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def ms(value):
    return "" if value is None else (f"{value:.1f} ms" if value >= 1 else f"{value:.3f} ms")


def scale_of(report):
    return {f["name"]: f["scale"] for f in report["declarations"]["fixtures"]}


def fixtures_of(report):
    return [f["name"] for f in report["declarations"]["fixtures"]]


def solved(report):
    return [r for r in report["solve"] if "harness_failure" not in r]


def failure_kind(row):
    error = row.get("error") or {}
    return error.get("ode_failure") or error.get("kind")


def oracle_block(report):
    twins = {t["fixture"]: t for t in report["twin_checks"]}
    checks = {c["fixture"]: c["max_error_over_scale"] for c in report["oracle_self_checks"]}
    rows = []
    for name in fixtures_of(report):
        twin = twins.get(name, {})
        rows.append([f"`{name}`", sci(checks.get(name)) if name in checks else "(no closed form)",
                     sci(twin.get("max_relative_difference")), sci(twin.get("max_lifted_pair_difference"))])
    return table(["fixture", "Radau oracle vs closed form, max error / scale",
                  "twin vs compiled right-hand side, max relative difference", "TMDD lifted pair, max difference"],
                 ["---", "---:", "---:", "---:"], rows)


def gate_block(report):
    gate = report["gate"]
    labels = [
        ("a", "a_negative_amounts", "(a) an accepted or written-out amount below -10 atol at rtol <= 1e-6"),
        ("b", "b_domain_failures", "(b) a failed solve at a valid coordinate whose trial left the domain at a negative amount"),
        ("b", "b_domain_share", "(b) domain errors at negative amounts >= 5% of step attempts"),
        ("b", "b_subject_failures", "(b) a population run with failed subjects in which a trial left the domain"),
        ("c", "c_loose_tolerance_refused", "(c) a loose-tolerance run good and cheap enough to want, refused by (a) or (b)"),
    ]
    rows = []
    for criterion, key, label in labels:
        cases = gate[key]
        where = sorted({(c["fixture"], c["method"]) for c in cases})
        shown = ", ".join(f"`{f}`/{m}" for f, m in where[:6]) + (f" and {len(where) - 6} more" if len(where) > 6 else "")
        rows.append([label, "**tripped**" if cases else "no", len(cases), shown])
    return table(["criterion", "outcome", "runs", "fixture/stepper"], ["---", "---", "---:", "---"], rows)


def admissibility_block(report):
    """Per stepper: the smallest accepted or written-out amount, over the fixture's scale, and how
    often it fell below -10 atol, at rtol <= 1e-6 (every scenario) and at 1e-4/1e-5."""
    scale = scale_of(report)
    rows = []
    for method in METHODS:
        tight = [r for r in solved(report) if r["method"] == method and r["rtol"] <= 1e-6 and r.get("min_amount") is not None]
        loose = [r for r in solved(report) if r["method"] == method and r["rtol"] > 1e-6 and r.get("min_amount") is not None]

        def worst(rows_):
            if not rows_:
                return None, ""
            row = min(rows_, key=lambda r: r["min_amount"] / scale[r["fixture"]])
            return row["min_amount"] / scale[row["fixture"]], f"`{row['fixture']}` {row['variant']}, {row['order']}, rtol {sci(row['rtol'], 0)}"

        tight_low, tight_where = worst(tight)
        loose_low, loose_where = worst(loose)
        rows.append([method, len(tight), sum(r["negative"] for r in tight), sci(tight_low), tight_where,
                     sum(r["negative"] for r in loose), sci(loose_low), loose_where])
    return table(["stepper", "runs at rtol <= 1e-6", "below -10 atol", "smallest amount / scale", "where",
                  "below -10 atol at 1e-4, 1e-5", "smallest amount / scale", "where"],
                 ["---", "---:", "---:", "---:", "---", "---:", "---:", "---"], rows)


def domain_block(report):
    rows = []
    for method in METHODS:
        runs = [r for r in solved(report) if r["method"] == method]
        failed = [r for r in runs if not r["ok"]]
        kinds = defaultdict(int)
        for r in failed:
            kinds[failure_kind(r)] += 1
        evaluated = [r["min_evaluated"] / scale_of(report)[r["fixture"]] for r in runs if r.get("min_evaluated") is not None]
        rows.append([
            method, len(runs),
            sum(1 for r in runs if r.get("domain_errors_at_negative", 0) > 0),
            sum(r.get("domain_errors_at_negative", 0) for r in runs),
            sum(1 for r in runs if r.get("boundary_domain_errors", 0) > 0),
            len(failed),
            ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())),
            sci(min(evaluated)) if evaluated else "",
        ])
    return table(["stepper", "runs", "runs whose trial left the domain at a negative amount",
                  "such evaluations", "runs with an evaluation refused at an admissible point", "failed runs", "failures by kind",
                  "smallest amount at any evaluation point / scale"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---", "---:"], rows)


def silent_block(report):
    """Runs that returned without an error and are wrong: the failure a positivity question is
    really about, since an amount below zero that no test catches reaches a prediction."""
    rows = []
    rtols = sorted({r["rtol"] for r in solved(report)}, reverse=True)
    for method in METHODS:
        row = [method]
        for rtol in rtols:
            ok = [r for r in solved(report) if r["method"] == method and r["rtol"] == rtol and r["ok"]
                  and r.get("prediction_error") is not None]
            wrong = [r for r in ok if r["prediction_error"] > 1e-2]
            worse = [r for r in ok if r["prediction_error"] > 1.0]
            negative = [r for r in worse if (r.get("min_amount") or 0.0) < 0.0]
            row.append(f"{len(wrong)} / {len(worse)} / {len(negative)} of {len(ok)}" if ok else "")
        rows.append(row)
    return table(["stepper"] + [f"rtol {sci(r, 0)}" for r in rtols], ["---"] + ["---:"] * len(rtols), rows)


def silent_cases_block(report):
    scale = scale_of(report)
    cases = sorted((r for r in solved(report) if r["ok"] and (r.get("prediction_error") or 0.0) > 1.0),
                   key=lambda r: -r["prediction_error"])
    rows = [[f"`{r['fixture']}`", r["variant"], r["method"], r["order"], sci(r["rtol"], 0), sci(r["prediction_error"]),
             sci((r.get("min_amount") or 0.0) / scale[r["fixture"]]), r.get("accepted_steps") or "",
             (r.get("work") or {}).get("rhs_evaluations") or ""] for r in cases]
    if not rows:
        return "No run returned a prediction more than 100% wrong without an error."
    return table(["fixture", "scenario", "stepper", "order", "rtol", "relative error", "smallest amount / scale",
                  "accepted steps", "right-hand-side evaluations"],
                 ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:"], rows)


def loose_block(report):
    """value_only, base scenario: the error at a loose tolerance, what the default costs more, and
    the population objective's distance from the reference there."""
    cost = {(r["fixture"], r["method"], r["order"], r["rtol"]): r["wall_ms"] for r in report["cost"] if r["ok"]}
    gaps = {(r["fixture"], r["method"], r["rtol"]): r.get("objective_gap") for r in report["objective"]
            if r.get("eta_start") is None and not r.get("reference")}
    error = {(r["fixture"], r["method"], r["rtol"]): r for r in solved(report)
             if r["variant"] == "base" and r["order"] == "value_only"}
    rows = []
    for fixture in fixtures_of(report):
        for method in METHODS:
            if method == "rodas4_jet":
                continue
            row = [f"`{fixture}`", method]
            for rtol in (1e-4, 1e-5):
                run = error.get((fixture, method, rtol))
                row.append("failed" if run and not run["ok"] else sci(run and run.get("prediction_error")))
                default, loose = cost.get((fixture, method, "value_only", 1e-8)), cost.get((fixture, method, "value_only", rtol))
                row.append(f"{default / loose:.1f}x" if default and loose else "")
                row.append(sci(abs(gaps[(fixture, method, rtol)])) if gaps.get((fixture, method, rtol)) is not None else "")
            rows.append(row)
    header = ["fixture", "stepper"]
    for rtol in ("1e-4", "1e-5"):
        header += [f"error at {rtol}", f"default (1e-8) cost over {rtol}", f"objective gap at {rtol}"]
    return table(header, ["---", "---"] + ["---:"] * 6, rows)


def objective_block(report):
    rows = []
    for fixture in fixtures_of(report):
        for method in METHODS:
            runs = [r for r in report["objective"] if r.get("fixture") == fixture and r.get("method") == method
                    and not r.get("reference") and "harness_failure" not in r]
            if not runs:
                continue
            row = [f"`{fixture}`", method]
            for rtol in (1e-4, 1e-6, 1e-8):
                at = [r for r in runs if r["rtol"] == rtol]
                zero = next((r for r in at if r.get("eta_start") is None), None)
                gap = zero.get("objective_gap") if zero else None
                failed = sum(r.get("failed_subjects") or 0 for r in at)
                total = 12 * len(at)
                negative = sum(r.get("domain_errors_at_negative") or 0 for r in at)
                cell = sci(abs(gap)) if gap is not None else ("error" if zero and not zero.get("ok") else "")
                row += [cell, f"{failed}/{total}" if failed else "0", negative or ""]
            rows.append(row)
    header = ["fixture", "stepper"]
    for rtol in ("1e-4", "1e-6", "1e-8"):
        header += [f"objective gap {rtol}", f"failed subjects {rtol}", f"domain errors at negative amounts {rtol}"]
    return table(header, ["---", "---"] + ["---:"] * 9, rows)


def prototype_block(report):
    rows = []
    for scheme in SCHEMES:
        runs = [r for r in report["prototype"] if r.get("scheme") == scheme and "harness_failure" not in r]
        ok = [r for r in runs if r["ok"]]
        stage_min = min((v for r in runs for v in (r.get("min_any_stage") or []) if v is not None), default=None)
        invariant = max((r["invariant_residual"] for r in ok if r.get("invariant_residual") is not None
                         and not r["fixture"].startswith("tmdd") and r["variant"] != "order_positive_start"), default=None)
        lifted = max((r["lifted_invariant_residual"] for r in ok if r.get("lifted_invariant_residual") is not None
                      and r["variant"] != "order_positive_start"), default=None)
        gap = max((r.get("max_lift_gap") or 0.0 for r in ok if r["fixture"].startswith("tmdd")
                   and r.get("rtol") is not None and r["rtol"] <= 1e-6), default=None)
        folded = sum(r.get("folded_terms") or 0 for r in runs)
        rows.append([scheme, len(runs), len(runs) - len(ok), sci(stage_min), sci(invariant), sci(lifted), sci(gap), folded])
    return table(["scheme", "runs", "failed (step budget or non-finite)", "smallest stage value, any run",
                  "invariants of the linear, MM and Hill fixtures, max residual / scale",
                  "TMDD lifted invariants, max residual / scale",
                  "TMDD lifted pair, max disagreement at rtol <= 1e-6", "MPDeC terms folded"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


ORDER_FLOOR = 1e-11  # a halving whose finer error is below this is rounding, not order


def pairwise_orders(report, fixture, scheme, variant="order"):
    """The order of each halving of the fixed step, `log2(e(h) / e(h/2))`, over the halvings whose
    finer error is above the rounding floor, coarsest first."""
    runs = sorted((r for r in report["prototype"] if r["fixture"] == fixture and r["variant"] == variant
                   and r.get("scheme") == scheme and r.get("ok")), key=lambda r: -r["fixed_dt"])
    errors = [r["state_error_over_scale"] for r in runs]
    return [math.log2(a / b) for a, b in zip(errors, errors[1:]) if b >= ORDER_FLOOR and a > 0]


def observed_orders(report, variant="order"):
    """`{(fixture, scheme): (finest order, smallest, largest)}`."""
    out = {}
    for fixture in fixtures_of(report):
        for scheme in SCHEMES:
            orders = pairwise_orders(report, fixture, scheme, variant)
            if orders:
                out[(fixture, scheme)] = (orders[-1], min(orders), max(orders))
    return out


def order_cell(entry):
    if entry is None:
        return ""
    finest, low, high = entry
    return f"{finest:.2f} ({low:.2f} to {high:.2f})"


def order_block(report):
    empty, positive = observed_orders(report), observed_orders(report, "order_positive_start")
    rows = []
    for fixture in fixtures_of(report):
        rows.append([f"`{fixture}`", "declared"] + [order_cell(empty.get((fixture, s))) for s in SCHEMES])
        rows.append(["", "empty compartments filled"] + [order_cell(positive.get((fixture, s))) for s in SCHEMES])
    return table(["fixture", "start"] + [f"{s} (nominal {NOMINAL_ORDER[s]})" for s in SCHEMES],
                 ["---", "---"] + ["---:"] * len(SCHEMES), rows)


def frontier(report, fixture, target):
    """The cheapest base-scenario run reaching relative prediction error <= target: production
    (value-only) and prototype, each `(wall_ms, label)`."""
    production = [r for r in solved(report) if r["fixture"] == fixture and r["variant"] == "base"
                  and r["order"] == "value_only" and r["ok"] and r.get("prediction_error") is not None
                  and r["prediction_error"] <= target]
    prototype = [r for r in report["prototype"] if r["fixture"] == fixture and r["variant"] == "base"
                 and r.get("ok") and r.get("prediction_error") is not None and r["prediction_error"] <= target
                 and r.get("fixed_dt") is None]
    best = lambda rows, label: min(((r["wall_ms"], label(r)) for r in rows), default=(None, "none"))
    return (best(production, lambda r: f"{r['method']} {sci(r['rtol'], 0)}"),
            best(prototype, lambda r: f"{r['scheme']} {sci(r['rtol'], 0)}"))


def frontier_block(report):
    rows = []
    for fixture in fixtures_of(report):
        row = [f"`{fixture}`"]
        for target in ERROR_TARGETS:
            (p_ms, p_label), (q_ms, q_label) = frontier(report, fixture, target)
            row += [f"{ms(p_ms)} ({p_label})" if p_ms is not None else "none",
                    f"{ms(q_ms)} ({q_label})" if q_ms is not None else "none",
                    f"{q_ms / p_ms:.1f}x" if p_ms and q_ms else ""]
        rows.append(row)
    header = ["fixture"]
    for target in ERROR_TARGETS:
        t = sci(target, 0)
        header += [f"cheapest production run, error <= {t}", f"cheapest prototype run, error <= {t}", "prototype over production"]
    return table(header, ["---"] + ["---"] * 2 + ["---:"] + ["---"] * 2 + ["---:"], rows)


def boundary_block(report):
    """Scenarios the production steppers could not run at all, and what the prototypes did there."""
    failing = defaultdict(set)
    for r in solved(report):
        if not r["ok"] and r.get("boundary_domain_errors", 0) > 0 and r.get("domain_errors_at_negative", 0) == 0:
            failing[(r["fixture"], r["variant"])].add(r["method"])
    rows = []
    for (fixture, variant), methods in sorted(failing.items()):
        total = {r["method"] for r in solved(report) if r["fixture"] == fixture and r["variant"] == variant}
        protos = [r for r in report["prototype"] if r["fixture"] == fixture and r["variant"] == variant]
        ok = [r for r in protos if r.get("ok")]
        best = min((r["prediction_error"] for r in ok if r.get("prediction_error") is not None), default=None)
        rows.append([f"`{fixture}`", variant, f"{len(methods)}/{len(total)}", f"{len(ok)}/{len(protos)}", sci(best)])
    if not rows:
        return "No scenario was refused at an admissible point."
    return table(["fixture", "scenario", "production steppers refused", "prototype runs completed", "best prototype error"],
                 ["---", "---", "---:", "---:", "---:"], rows)


def gate_a_cases(report):
    """Gate (a)'s cases, loosest tolerance first, each with its share of the scale."""
    scale = scale_of(report)
    cases = sorted(report["gate"]["a_negative_amounts"], key=lambda c: -c["rtol"])
    methods = sorted({c["method"] for c in cases})
    parts = [f"`{c['fixture']}` {c['variant']}, rtol {sci(c['rtol'], 0)} ({sci(abs(c['min_amount']) / scale[c['fixture']], 1)} of the scale)"
             for c in cases]
    return cases, methods, parts


def gate_a_block(report, before=None):
    """The reading of gate (a): which runs tripped it by its letter, and how far below zero. Where
    none did, the run kept as `_f9665452` (`before`) says which runs tripped it then."""
    scale = scale_of(report)
    cases, methods, parts = gate_a_cases(report)
    tight = [r for r in solved(report) if r["rtol"] <= 1e-6 and r.get("min_amount") is not None]
    worst = min(tight, key=lambda r: r["min_amount"] / scale[r["fixture"]])
    smallest = (f"the smallest over every run is {sci(worst['min_amount'] / scale[worst['fixture']], 1)} of the scale "
                f"(`{worst['method']}`, `{worst['fixture']}` {worst['variant']})")
    if cases:
        return (f"- **(a)** trips by its letter on {len(cases)} `{'`/`'.join(methods)}` value-only runs, whose smallest amounts are "
                f"{' and '.join(parts)}. No stepper put an amount materially below zero at rtol 1e-6 or tighter: "
                f"{smallest}.")
    text = (f"- **(a)** does not trip: no run put an amount below -10 atol at rtol 1e-6 or tighter, and {smallest}.")
    if before is not None:
        then, then_methods, then_parts = gate_a_cases(before)
        if then:
            text += (f" The run kept as `_{BEFORE.stem.rsplit('_', 1)[1]}` tripped it by its letter on {len(then)} "
                     f"`{'`/`'.join(then_methods)}` value-only runs, whose smallest amounts were {' and '.join(then_parts)}.")
    return text


def cost_range_block(report):
    """The prototype-over-production cost ratios of the frontier table, outside the rows where a
    prototype is cheaper."""
    ratios = {}
    for fixture in fixtures_of(report):
        for target in ERROR_TARGETS:
            (p_ms, _), (q_ms, _) = frontier(report, fixture, target)
            if p_ms and q_ms:
                ratios[(fixture, target)] = q_ms / p_ms
    cheaper = sorted((k for k, v in ratios.items() if v < 1.0), key=lambda k: ratios[k])
    rest = [v for k, v in ratios.items() if k not in cheaper]
    where = {}
    for fixture, target in cheaper:
        where.setdefault(fixture, []).append(sci(target, 0))
    named = "; ".join(f"`{fixture}` at {' and '.join(targets)}" for fixture, targets in where.items())
    return (f"The prototypes cost {min(rest):.1f}x to {max(rest):.0f}x the cheapest production run for the same accuracy, "
            f"growing with stiffness and accuracy. They are cheaper in {len(where)} fixtures only: {named}.")


def provenance_block(report):
    return (f"Report computed at `{report['head']}` (working tree dirty: {str(report['working_tree_dirty']).lower()}), "
            f"{report['workers']} concurrent requests; `{REPORT.as_posix()}`.")


BLOCKS = {
    "provenance": provenance_block,
    "gate_a": gate_a_block,
    "cost_range": cost_range_block,
    "oracle": oracle_block,
    "gate": gate_block,
    "admissibility": admissibility_block,
    "domain": domain_block,
    "silent": silent_block,
    "silent_cases": silent_cases_block,
    "loose": loose_block,
    "objective": objective_block,
    "prototype": prototype_block,
    "orders": order_block,
    "frontier": frontier_block,
    "boundary": boundary_block,
}


def render(text, report, path):
    before_path = Path(path).parent / "reports" / BEFORE.name
    before = json.loads(before_path.read_text()) if before_path.exists() else None
    for name, block in BLOCKS.items():
        content = block(report, before) if name == "gate_a" else block(report)
        text = replace_block(text, name, content, path)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads((Path(args.report) if args.report else root / REPORT).read_text())
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = render(text, report, readme)
    if args.check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to; run render_generic_ode_admissibility.py")
        return
    readme.write_bytes(rendered.encode())


if __name__ == "__main__":
    main()
