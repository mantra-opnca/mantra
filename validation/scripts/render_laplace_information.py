#!/usr/bin/env python3
"""Render the pages of the Laplace-information study (issue #53) from its reports, failing when a
statement of the page no longer holds.

    python3 validation/scripts/render_laplace_information.py [ROOT] --mode smoke|full [--check]

Every tier states, and this script fails otherwise:

- every planned replicate is counted under exactly one outcome at the fit and at the truth;
- in the linear control every factor is one within `1e-6`, observed and expected;
- the conditional-only Hessian is told apart from the exact information in every compared fit,
  and is farther from it than the Laplace Hessian in every one of a supported cell's;
- the two oracles agree within five Monte Carlo errors, and the command's section reads the
  relative eigenvalues the oracle does within `SECTION`;
- no mean of the exact score over the simulated subjects is away from zero at `SCORE_P`, by a t
  test over the batches;
- the runner's output is the same at 1, 2 and 8 threads.

The full tier's report must also carry the frozen protocol's digest and a clean tree.
"""
import argparse
import json
import sys
from pathlib import Path

from scipy.stats import spearmanr, t as student

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import laplace_information_common as common  # noqa: E402
from evidence_tier import (  # noqa: E402
    add_mode_argument,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Where the Laplace information can stand for the exact one (issue #53)"
FULL_RECIPE = "laplace-information-study"
SECTION = 0.02
SCORE_P = 1e-4


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"laplace_information: {message}")


def g(value, spec=".3f"):
    return "" if value is None else format(value, spec)


def span(entry, spec=".3f"):
    return "" if entry is None else f"{g(entry['median'], spec)} ({g(entry['min'], spec)} to {g(entry['max'], spec)})"


def checks(report, protocol, mode):
    if not report["thread_invariant"]:
        fail("the runner's output depends on its thread count")
    for name, cell in report["cells"].items():
        for where in ("fitted", "truth"):
            if sum(cell[where]["outcomes"].values()) != cell[where]["planned"]:
                fail(f"{name}: the outcomes at the {where} point do not add up to the planned replicates")
        control = cell["conditional_only"]
        if control["told_apart"] != control["compared"]:
            fail(f"{name}: the conditional-only Hessian was not told apart in "
                 f"{control['compared'] - control['told_apart']} of {control['compared']} fits")
        if cell["fitted"]["class"] == "supported" and control["farther"] != control["compared"]:
            fail(f"{name}: the conditional-only Hessian was as near as Laplace's in "
                 f"{control['compared'] - control['farther']} of {control['compared']} fits")
        second = cell["controls"].get("importance_against_quadrature")
        if second and not second["largest_z"] < 5.0:
            fail(f"{name}: the two oracles are {second['largest_z']:.1f} Monte Carlo errors apart")
        section = cell["controls"].get("section_against_oracle")
        if section is not None and section > SECTION:
            fail(f"{name}: the command's section is {section:g} from the oracle's relative eigenvalues")
        for score in cell["expected"].get("exact_score_t", []):
            if 2 * student.sf(abs(score), report["sizes"]["expected_batches"] - 1) < SCORE_P:
                fail(f"{name}: the exact score's mean is {abs(score):.1f} standard errors from zero")
    linear = report["cells"]["linear"]
    if max(linear["fitted"]["factors"] + linear["truth"]["factors"] + [linear["expected"]["factor"]]) > 1 + 1e-6:
        fail("the linear control is not exact")
    if mode == "full":
        common.require_frozen(protocol)
        if report["protocol_digest"] != common.protocol_digest(protocol):
            fail("the report was computed under another protocol")
        if report["working_tree_dirty"]:
            fail("the report was computed on a dirty tree")


def claims(report):
    """What the full page's prose says of the recorded study."""
    cells = report["cells"]
    weak = {"sparse1", "saturated"}
    for name, cell in cells.items():
        expected = cell["expected"]["factor"]
        if (expected > 1.1) != (name in weak):
            fail(f"{name}: the prose says its expected factor is {'above' if name in weak else 'within'} 1.1")
        kept = (cell["direction"] or {}).get("decrease_ratio")
        if kept and kept["median"] < 0.9:
            fail(f"{name}: the natural-gradient step keeps less than 90% of the exact decrease")
    for name in ("rich", "two_endpoints", "iov2", "iov3"):
        if cells[name]["fitted"]["class"] != "supported":
            fail(f"{name}: the prose calls its observed information at the fit supported")
    for name in ("blq30", "blq60"):
        if cells[name]["fitted"]["class"] != "unsupported":
            fail(f"{name}: the prose calls its observed information at the fit unsupported")
    metric = cells["blq60"]["metric"]
    below = sum(entry["value"] < 0.6 for entry in metric["standard_error_ratio"])
    if metric["mean_largest"]["value"] < 5 or below < 5:
        fail("blq60: the prose says the fitter's metric claims several times the information")
    largest = [cells[n]["metric"]["mean_largest"]["value"] for n in ("blq10", "blq30", "blq60")]
    if largest != sorted(largest):
        fail("the prose says the metric's largest eigenvalue grows with the censored share")
    if (association(report)[1] or 0) > 0.5:
        fail("the prose says the predicted gain does not track the factor across cells")


def association(report):
    """Over the data sets of the cells the decision is open in: does a larger predicted gain go
    with a larger factor? Between the cells' medians, and within each cell."""
    between, rows = [], []
    for name, cell in report["cells"].items():
        found = cell["adequacy"]
        if name == "linear" or not found:
            continue
        gains = sorted(r["mean_absolute_gain"] for r in found)
        factors = sorted(r["factor"] for r in found)
        middle = len(found) // 2
        between.append((gains[middle], factors[middle]))
        within = (spearmanr([r["mean_absolute_gain"] for r in found], [r["factor"] for r in found])[0]
                  if len(found) > 4 else None)
        flagged = sum(r["smallest_prior_whitened_eigenvalue"] < 0.3 for r in found)
        rows.append([name, len(found), g(gains[middle], ".4f"), g(factors[middle]), g(within, ".2f"),
                     f"{flagged}/{len(found)}"])
    overall = (spearmanr([b[0] for b in between], [b[1] for b in between])[0] if len(between) > 4 else None)
    return rows, overall


def blocks_of(report, mode):
    cells = report["cells"]
    sizes = report["sizes"]
    stem = lambda name: f"![{name}](assets/{asset_name(name, 'png', mode)})"  # noqa: E731
    blocks = {}
    if mode == "full":
        blocks["stamp"] = (f"Computed at {evidence_provenance.describe(report)}. Each cell: {sizes['replicates']} data sets of "
                           f"{sizes['subjects']} subjects, and {sizes['expected_subjects']} simulated subjects for "
                           f"the expected information.")
    blocks["outcome"] = table(
        ["cell", "regime", "observed information at the fit", "expected information at the truth",
         "observed, deciding factor", "expected, factor"],
        [[name, cell["regime"], f"**{cell['fitted']['class']}**", f"**{cell['expected']['class']}**",
          g(cell["fitted"].get("quantile_factor")) or ("" if cell["fitted"]["class"] == "inconclusive" else "no Laplace information"),
          g(cell["expected"].get("factor"))] for name, cell in cells.items()], left=4)
    blocks["figure"] = stem("information")
    blocks["observed"] = table(
        ["cell", "records below the limit", "converged fits", "outcomes at the fit", "largest factor, median (range)",
         "smallest relative eigenvalue", "largest relative eigenvalue", "weakest direction turned by (degrees)",
         "exact maximum, one step away (SEs)", "class at the truth"],
        [[name, f"{100 * cell['censored_share']:.0f}%", f"{cell['converged_fits']}/{cell['fitted']['planned']}",
          ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in cell["fitted"]["outcomes"].items()),
          span(cell["fitted"].get("factor")), span(cell["fitted"].get("smallest_relative_eigenvalue")),
          span(cell["fitted"].get("largest_relative_eigenvalue")),
          span(cell["fitted"].get("weakest_direction_angle"), ".1f"), span(cell["displacement"], ".2f"),
          cell["truth"]["class"]]
         for name, cell in cells.items()])
    rows = []
    for name, cell in cells.items():
        ratios = cell["fitted"].get("standard_error_ratio")
        metric = (cell["metric"] or {}).get("standard_error_ratio")
        bias = cell["expected"].get("bias")
        for index, parameter in enumerate(cell["parameters"]):
            rows.append([name, f"`{parameter}`", span(ratios[index]) if ratios else "",
                         f"{bias[index]['value']:+.3f} ({1.96 * bias[index]['error']:.3f})" if bias else "",
                         f"{metric[index]['value']:.2f} ({1.96 * metric[index]['error']:.2f})" if metric else ""])
    blocks["consequences"] = "\n\n".join([stem("consequences"), table(
        ["cell", "coordinate", "Laplace SE over exact SE, median (range)", "implied bias in SEs (95% half width)",
         "fitter's metric at the truth, its SE over the exact one (95% half width)"],
        rows, left=2)])
    blocks["expected"] = table(
        ["cell", "smallest relative eigenvalue (SE)", "largest relative eigenvalue (SE)",
         "fitter's metric, smallest (SE)", "fitter's metric, largest (SE)", "natural-gradient angle (degrees)",
         "decrease kept"],
        [[name,
          *[f"{cell['expected'][k]['value']:.3f} ({cell['expected'][k]['error']:.3f})" if k in cell["expected"]
            else "" for k in ("smallest", "largest")],
          *[f"{cell['metric'][k]['value']:.3f} ({cell['metric'][k]['error']:.3f})"
            if (cell["metric"] or {}).get(k) else "" for k in ("mean_smallest", "mean_largest")],
          *[span(cell["direction"][k], spec) if cell["direction"] else ""
            for k, spec in (("angle", ".1f"), ("decrease_ratio", ".3f"))]] for name, cell in cells.items()])
    part = cells["two_endpoints"]["endpoints"]
    blocks["endpoints"] = table(
        ["part", "share of the whole, exact", "share of the whole, Laplace"],
        [[label, span(part["exact"][k]), span(part["laplace"][k])] for k, label in (
            ("parent", "parent records alone"), ("metabolite", "metabolite records alone"),
            ("remainder", "whole less both (never divided)"))])
    rows, overall = association(report)
    text = "" if overall is None else (
        f"Spearman correlation between the cells' median predicted gain and median factor: {overall:.2f}.")
    blocks["prediction"] = "\n\n".join(filter(None, [stem("prediction"), table(
        ["cell", "fits", "median predicted gain", "median factor", "correlation within the cell",
         "fits with a subject under the curvature flag (0.3)"], rows), text]))
    rows = []
    for name, cell in cells.items():
        control, found = cell["conditional_only"], cell["controls"]
        second = found.get("importance_against_quadrature")
        rows.append([name, f"{control['told_apart']}/{control['compared']}",
                     f"{control['farther']}/{control['compared']}", span(control["factor"]),
                     control["not_positive_definite"],
                     g(second and second["largest_z"], ".1f"), g(found.get("section_against_oracle"), ".1e"),
                     g(max((abs(v) for v in cell["expected"].get("exact_score_t", [])), default=None), ".1f"),
                     g((cell["fitted"].get("reference_resolution") or {}).get("max"), ".1e")])
    blocks["controls"] = table(
        ["cell", "conditional-only Hessian told apart", "farther than Laplace's", "its factor where positive definite", "not positive definite",
         "two oracles, largest z", "command's section, largest difference", "exact score's mean, largest t",
         "oracle's own resolution, largest"], rows)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    directory = Path(args.root).resolve() / "validation/laplace_information"
    report = json.loads(report_path(directory / "reports", "study", args.mode).read_text())
    protocol = common.load_protocol(directory)
    checks(report, protocol, args.mode)
    if args.mode == "full":
        claims(report)
    blocks = blocks_of(report, args.mode)
    if args.check:
        check_readme_blocks(directory, args.mode, blocks, TITLE, FULL_RECIPE, Path(__file__).name)
    else:
        splice_readme_blocks(directory, args.mode, blocks, TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
