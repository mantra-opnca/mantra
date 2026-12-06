#!/usr/bin/env python3
"""Render the FREM geometry study's pages (issue #213) from its reports, failing when a statement
of the page no longer holds.

    python3 validation/scripts/render_frem_geometry.py [ROOT] --mode smoke|full [--check]

Every tier states, and this script fails otherwise (the last three of the cells not marked
`stress`, which are reported as they come):

- every planned replicate is counted under exactly one status;
- the association summaries computed by `mantra-frem`'s conditioning agree with the oracle's
  sweep, elimination determinants and inertia bisection within `1e-9` in every replicate;
- at every converged fit the oracle's quadrature left no subject without a value, and doubling
  its nodes moved the information by less than the protocol's `integration_information` of its
  largest entry;
- the same model recorded in other units, or about other references, moves no `A` by more than
  the protocol's `invariance_nats` where both fits converged.

The full tier's outcome block is written by the frozen protocol's rule itself
(`frem_geometry_common.decide` on `reports/study.json`), and this script refuses to write it
unless the protocol's digest is its own and the report's, and the report was computed at a clean
tree.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import frem_geometry_common as common  # noqa: E402
from evidence_tier import (  # noqa: E402
    MODES,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "FREM association geometry and observed-data information (issue #213)"
FULL_RECIPE = "frem-geometry-study"


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def timed(headers, rows, mode, left=1):
    """A table whose last columns named `seconds` are run times: the full page states them, and
    the smoke page, which every validation run rewrites and compares, leaves them out."""
    if mode == "smoke":
        keep = [i for i, header in enumerate(headers) if "seconds" not in header]
        headers = [headers[i] for i in keep]
        rows = [[row[i] for i in keep] for row in rows]
    return table(headers, rows, left=left)


def fail(message):
    raise SystemExit(f"frem_geometry: {message}")


def g(value, spec=".3g"):
    return "" if value is None else format(value, spec)


def share(entry):
    return "" if not entry["planned"] else f"{entry['covered']}/{entry['planned']}"


def checks(report, protocol):
    """What every tier states of its report."""
    for name, cell in report["cells"].items():
        if sum(cell["statuses"].values()) != cell["planned"]:
            fail(f"{name}: the statuses do not add up to the planned replicates")
        if cell["stress"]:
            # A stress cell is reported as it comes: fits at a boundary, where the oracle's
            # quadrature has nothing regular to integrate.
            continue
        agreement = cell["association_against_oracle"]
        if agreement and agreement["max"] > 1e-9:
            fail(f"{name}: the association summaries are {agreement['max']:g} from the oracle")
        if cell["integration_error"]["failed_subjects"]:
            fail(f"{name}: the oracle's quadrature refused {cell['integration_error']['failed_subjects']} subject(s)")
        error = cell["integration_error"]["information"]
        if error and error["max"] > protocol["thresholds"]["integration_information"]:
            fail(f"{name}: doubling the nodes moved the information by {error['max']:g} of its scale")
    limit = protocol["thresholds"]["invariance_nats"]
    for entry in report["invariance"]:
        if entry["status"] != "ok":
            fail(f"invariance on {entry['cell']} failed: {entry['error']}")
        for variant in entry["variants"]:
            if variant["kind"] != "same model":
                continue
            if variant["status"] != "ok":
                fail(f"{entry['cell']}: `{variant['variant']}` could not be fitted: {variant['error']}")
            converged = entry["base"]["converged"] and variant["converged"]
            if converged and variant["largest_association_change"] > limit:
                fail(f"{entry['cell']}: `{variant['variant']}` is the same model and moved an association "
                     f"by {variant['largest_association_change']}")


def blocks_of(report, protocol, mode):
    cells = report["cells"]
    blocks = {}
    blocks["counts"] = table(
        ["cell", "design", "joint covariance", "covariate mask", "residual SD", "planned", "outcomes",
         "converged", "Laplace Hessian positive definite", "exact information positive definite",
         "near-singular joint covariance", "stress"],
        [[name, protocol["cells"][name]["design"], protocol["cells"][name]["correlation"],
          protocol["cells"][name]["mask"], g(protocol["cells"][name]["sigma_prop"]), cell["planned"],
          ", ".join(f"{count} {status}" for status, count in cell["statuses"].items()), cell["converged"],
          cell["information_status"]["laplace"]["positive_definite"],
          cell["information_status"]["exact"]["positive_definite"], cell["near_singular"]["fits"],
          "yes" if cell["stress"] else ""]
         for name, cell in cells.items()], left=4)

    rows = []
    for name, cell in cells.items():
        for estimand in common.PRIMARY_ASSOCIATION:
            entry = cell["estimands"][estimand]
            coverage = entry["coverage"]
            rows.append([name, estimand, g(entry["truth"], ".4f"), g(entry.get("mean"), ".4f"),
                         g(entry.get("median"), ".4f"), g(entry.get("empirical_sd"), ".3f"),
                         g(coverage["laplace/identity"]["mean_standard_error"], ".3f"),
                         share(coverage["laplace/identity"]), share(coverage["laplace/log"]),
                         share(coverage["exact/identity"]), share(coverage["exact/log"])])
    blocks["association"] = table(
        ["cell", "summary (nats)", "truth", "mean estimate", "median estimate", "empirical SD",
         "mean delta-method SE",
         "covered, Laplace", "covered, Laplace, log scale", "covered, exact", "covered, exact, log scale"],
        rows, left=2)

    rows = []
    for name, cell in cells.items():
        for estimand in common.PRIMARY_CONDITIONAL + ["R2[ETA_CL|WT+AGE]", "R2[ETA_V|WT+AGE]"]:
            entry = cell["estimands"][estimand]
            coverage = entry["coverage"]
            rows.append([name, estimand, g(entry["truth"], ".4g"), g(entry.get("mean"), ".4g"),
                         g(entry.get("empirical_sd"), ".3g"),
                         g(coverage["laplace/identity"]["mean_standard_error"], ".3g"),
                         share(coverage["laplace/identity"]), share(coverage["exact/identity"])])
    blocks["conditional"] = table(
        ["cell", "quantity", "truth", "mean estimate", "empirical SD", "mean delta-method SE",
         "covered, Laplace", "covered, exact"], rows, left=2)

    def spread(entry, spec=".3g"):
        return "" if not entry else f"{entry['median']:{spec}} ({entry['min']:{spec}} to {entry['max']:{spec}})"

    rows = []
    for name, cell in cells.items():
        against = cell["laplace_against_exact"]
        ratios = [r for r in cell["standard_error_ratio_laplace_over_exact"].values() if r]
        rows.append([
            name, spread(against["objective_difference_nats"]),
            spread(against["information_relative_frobenius"], ".2e"),
            spread(against["newton_decrement"]),
            "" if not ratios else f"{min(r['min'] for r in ratios):.3f} to {max(r['max'] for r in ratios):.3f}",
            "" if not ratios else f"{min(r['median'] for r in ratios):.3f} to {max(r['median'] for r in ratios):.3f}"])
    blocks["laplace"] = table(
        ["cell", "Laplace objective less exact, nats: median (range)",
         "Hessian against exact information, relative Frobenius: median (range)",
         "estimate to the exact maximum, exact SEs: median (range)",
         "SE ratio Laplace over exact, all quantities and replicates",
         "SE ratio, range of the medians"], rows)

    rows = []
    for name, cell in cells.items():
        expected = cell.get("expected_information")
        if not expected:
            continue
        ratios = []
        for label, asymptotic in expected.get("asymptotic_sd", {}).items():
            empirical = expected["empirical_sd"][label]
            if empirical:
                ratios.append(empirical / asymptotic)
        rows.append([name, expected["replicates"],
                     g(expected["information_equality_relative_frobenius"], ".3f"),
                     g(expected.get("laplace_against_exact_at_truth_relative_frobenius"), ".2e"),
                     "" if not ratios else f"{min(ratios):.2f} to {max(ratios):.2f}"])
    blocks["expected"] = table(
        ["cell", "replicates", "score outer product against mean observed information, relative Frobenius",
         "mean Laplace Hessian against it, at the truth", "empirical SD over asymptotic SD, chart coordinates"],
        rows)

    rows = []
    for name, cell in cells.items():
        for setting, entry in cell.get("louis", {}).items():
            spec = protocol["louis"]["settings"][setting]
            rows.append([
                name, f"`{setting}`: {spec['chains']} chains, {spec['draws']} draws",
                f"{entry['ok']}/{entry['requested']}",
                "" if not entry["entries"] else f"{entry['entries_within_the_t_interval']}/{entry['entries']}",
                g(entry["largest_distance_in_standard_errors"], ".1f"),
                spread(entry["relative_frobenius"], ".2e"),
                "" if not entry["mean_relative_diagonal_error"] else g(entry["mean_relative_diagonal_error"]["median"], "+.2e"),
                f"{entry['positive_definite']}/{entry['ok']}",
                g(entry["worst_r_hat"], ".3f"), g(entry["smallest_effective_sample_size"], ".0f"),
                entry["failed_proposals"],
                "" if not entry["seconds"] else g(entry["seconds"]["median"], ".1f")])
    blocks["louis"] = timed(
        ["cell", "setting", "estimates", "entries inside their 95% t interval", "largest distance (SEs)",
         "relative Frobenius error: median (range)", "mean relative diagonal error, median",
         "positive definite", "worst R-hat", "smallest ESS", "failed proposals", "seconds, median"],
        rows, mode, left=2)

    rows = []
    for name, cell in cells.items():
        for subset, entry in cell["log_score_gain"].items():
            rows.append([name, subset, g(entry["truth"], ".4f"), g(entry["median_promised"], ".4f"),
                         g(entry["median_realized"], ".4f"), g(entry["mean_at_the_true_law"], ".4f"),
                         g(entry["median_optimism"], "+.4f"), g(entry["mean_optimism"], "+.3g")])
    blocks["log_score"] = table(
        ["cell", "subset", "A(S) at the truth", "promised: median fitted A(S)",
         "realized on fresh subjects, fitted law, median", "realized, true law, mean",
         "promised less realized, median", "promised less realized, mean"],
        rows, left=2)

    seen, rows = set(), []
    for name, cell in cells.items():
        correlation = protocol["cells"][name]["correlation"]
        if correlation in seen or "redundancy" not in cell:
            continue
        seen.add(correlation)
        truth = cell["truth"]
        rows.append([correlation, g(truth["A[WT]"], ".4f"), g(truth["A[AGE]"], ".4f"),
                     g(truth["A[WT]"] + truth["A[AGE]"], ".4f"), g(truth["A[WT+AGE]"], ".4f"),
                     g(truth["A[AGE|WT]"], ".4f"),
                     g(truth["R2[ETA_CL|WT]"] + truth["R2[ETA_CL|AGE]"], ".3f"),
                     g(truth["R2[ETA_CL|WT+AGE]"], ".3f")])
    blocks["redundancy"] = table(
        ["joint covariance", "A(WT)", "A(AGE)", "sum of the two", "A(WT+AGE)", "A(AGE given WT)",
         "CL fraction explained, sum of the two", "CL fraction explained, pair"], rows)

    rows = []
    for entry in report["invariance"]:
        for variant in entry["variants"]:
            rows.append([entry["cell"], variant["variant"], variant["kind"],
                         "failed" if variant["status"] != "ok" else g(variant["largest_association_change"], ".2e"),
                         "" if variant["status"] != "ok" else g(variant["association"].get("A[WT+AGE]"), ".6f"),
                         "" if "converged" not in variant else
                         ("yes" if variant["converged"] and entry["base"]["converged"] else "no")])
    blocks["invariance"] = table(
        ["cell", "variant", "what it is", "largest change of an A (nats)", "A(WT+AGE)",
         "both fits converged"],
        rows, left=3)

    rows = []
    for name, cell in cells.items():
        integration = cell["integration_error"]
        agreement = cell["association_against_oracle"]
        rows.append([name, "" if not agreement else g(agreement["max"], ".1e"),
                     "" if not integration["nll"] else g(integration["nll"]["max"], ".1e"),
                     "" if not integration["information"] else g(integration["information"]["max"], ".1e"),
                     f"{integration['failed_subjects']} ({integration['failed_subjects_at_unconverged_fits']})",
                     "" if not cell["smallest_unexplained"] else g(cell["smallest_unexplained"]["min"], ".3f"),
                     "" if not cell["seconds"]["fit"] else g(cell["seconds"]["fit"]["median"], ".2f"),
                     "" if not cell["seconds"]["example"] else g(cell["seconds"]["example"]["median"], ".1f")])
    blocks["numerics"] = timed(
        ["cell", "association against the oracle, largest", "node doubling: objective (nats), largest",
         "node doubling: information over its scale, largest",
         "subjects the quadrature refused, converged fits (unconverged fits)",
         "smallest 1 - rho^2", "fit seconds, median", "audit seconds, median"], rows, mode)

    figures = ["association", "coverage", "laplace", "redundancy", "log_score", "louis", "mask"]
    captions = {
        "association": "Each subset's association across the cells",
        "coverage": "Coverage of the 95% intervals",
        "laplace": "Laplace standard errors and estimates against the exact likelihood",
        "redundancy": "Marginal summaries against the pair",
        "log_score": "Promised and realized log predictive density gain",
        "louis": "Production Louis information against the exact one",
        "mask": "What the covariate mask costs each coordinate"}
    root = Path(report["_root"]) / "validation/frem_geometry/assets"
    blocks["figures"] = "\n\n".join(
        f"![{captions[stem]}](assets/{asset_name(stem, 'png', mode)})"
        for stem in figures if (root / asset_name(stem, "png", mode)).exists())
    return blocks


def outcome_block(report, protocol):
    if protocol.get("status") != "frozen":
        fail("the full page states a decision, and the protocol is not frozen")
    digest = common.protocol_digest(protocol)
    if protocol.get("frozen_digest") != digest:
        fail("protocol.json is not the protocol that was frozen")
    if report["protocol"]["digest"] != digest:
        fail("reports/study.json was computed under another protocol")
    if report.get("working_tree_dirty"):
        fail("reports/study.json was not computed at a clean tree")
    decision = common.decide(protocol, report)
    association, information = decision["association_section"], decision["information_metric"]
    lines = [f"**Association section in `frem report`: `{association['decision']}`.** "
             + "; ".join(f"{name.split('_', 1)[0]} {'passed' if gate['passed'] else 'failed'}"
                         for name, gate in association["gates"].items()) + ".",
             "",
             f"**An observed-data information beyond the Laplace Hessian: `{information['decision']}`.** "
             + "; ".join(f"{name.split('_', 1)[0]} {'holds' if gate['passed'] else 'does not hold'}"
                         for name, gate in information["gates"].items()) + "."]
    gates = association["gates"]
    rows = [
        ["G1", "production summaries against the oracle, largest difference",
         g(gates["G1_oracle"]["largest_difference"], ".1e"), f"at most {gates['G1_oracle']['limit']:g}",
         "passed" if gates["G1_oracle"]["passed"] else "failed"],
        ["G2", "same-model variants, largest change of an A (nats)",
         g(gates["G2_invariance"]["largest_change_nats"], ".1e"), f"at most {gates['G2_invariance']['limit']:g}",
         "passed" if gates["G2_invariance"]["passed"] else "failed"],
        ["G3", f"A intervals ({gates['G3_calibration']['scale']} scale) outside the coverage band",
         len(gates["G3_calibration"]["misses"]),
         f"none outside {gates['G3_calibration']['band'][0]} to {gates['G3_calibration']['band'][1]}",
         "passed" if gates["G3_calibration"]["passed"] else "failed"],
        ["I1", "quantities whose Laplace interval or standard error departs from the exact one",
         len(information["gates"]["I1_need"]["findings"]), "any is a need",
         "holds" if information["gates"]["I1_need"]["passed"] else "does not hold"],
        ["I2", "Louis entries inside their 95% t interval, smallest share over the cells",
         g(information["gates"]["I2_feasible"]["smallest_share_within_t"], ".3f"),
         f"at least {information['gates']['I2_feasible']['limit']:g}",
         "holds" if information["gates"]["I2_feasible"]["passed"] else "does not hold"]]
    lines += ["", table(["gate", "what it reads", "value", "rule", "result"], rows, left=2)]
    misses = gates["G3_calibration"]["misses"]
    if misses:
        lines += ["", "G3's misses:", "", table(
            ["cell", "summary", "coverage of planned"],
            [[m["cell"], m["estimand"], g(m["coverage"], ".3f")] for m in misses], left=2)]
    findings = information["gates"]["I1_need"]["findings"]
    if findings:
        lines += ["", "I1's findings:", "", table(
            ["cell", "quantity", "median SE ratio", "Laplace coverage", "exact coverage"],
            [[f["cell"], f["estimand"], g(f.get("median_ratio"), ".3f"), g(f.get("laplace_coverage"), ".3f"),
              g(f.get("exact_coverage"), ".3f")] for f in findings], left=2)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/frem_geometry"
    protocol = common.load_protocol(layer)
    report = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    report["_root"] = str(root)
    checks(report, protocol)
    blocks = {}
    if args.mode == "full":
        blocks["stamp"] = (f"Computed at {evidence_provenance.describe(report)}: {report['replicates']} "
                           f"replicates of {report['subjects']} subjects in each of {len(report['cells'])} "
                           f"cells, {report['wall_seconds'] / 60:.0f} minutes on {report['cpu_workers']} workers.")
        blocks["outcome"] = outcome_block(report, protocol)
    blocks.update(blocks_of(report, protocol, args.mode))
    renderer = f"render_frem_geometry.py --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
