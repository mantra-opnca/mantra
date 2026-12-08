#!/usr/bin/env python3
"""Render the model-discrimination study's pages (issue #238) from its report, failing when a
statement of the page no longer holds.

    python3 validation/scripts/render_model_discrimination.py [ROOT] --mode smoke|full [--check]

Every tier states, and this script fails otherwise:

- every cell's outcomes add up: preferences, indeterminate and failed replicates are the
  replicates run, and every failure has a name;
- re-judging a checkpoint under another rule leaves the fits where they were (the same replicates
  run, the same iterations);
- the mapped analysis refuses the site pair's unit and every null scenario by name, and the
  parametric accelerators refuse the non-nested pair by name;
- a report run at several thread counts and resumed is one report.

The full tier's outcome is the protocol's rule applied to `reports/study.json`
(`model_discrimination_common.decide`); it is written only where the protocol is frozen, its
digest is the one the report recorded, and the report was computed at a clean tree.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import model_discrimination_common as common  # noqa: E402
from evidence_tier import (  # noqa: E402
    MODES, asset_name, check_readme_blocks, report_path, splice_readme_blocks)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Calibrated two-model discrimination (issue #238)"
FULL_RECIPE = "model-discrimination-study"
OUTCOMES = ("prefer_a", "prefer_b", "indeterminate", "failed")


def fail(message):
    raise SystemExit(f"model_discrimination: {message}")


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def g(value, spec=".3f"):
    return "" if value is None else format(value, spec)


def pct(rate):
    """A rate with its interval, as `0.123 [0.100, 0.150]`."""
    if rate is None or rate.get("rate") is None:
        return ""
    return f"{rate['rate']:.3f} [{rate['lower']:.3f}, {rate['upper']:.3f}]"


def studies(report):
    """Every summarized study report of the page, by a name."""
    parts = report["parts"]
    yield "simple", parts["simple"]["study"]
    for part in ("nested", "boundary", "error"):
        for name, study in parts[part].items():
            yield f"{part}/{name}", study
    yield "overlap", parts["overlap"]["study"]
    yield "endpoint/joint", parts["endpoint"]["joint"]
    for group in ("weighted", "left_out"):
        for name, study in parts["endpoint"][group].items():
            yield f"endpoint/{group}/{name}", study
    yield "site", parts["site"]["study"]
    for pair in ("nested", "error"):
        yield f"geometry/{pair}", parts["geometry"][pair]["study"]


def checks(report):
    parts = report["parts"]
    for name, study in studies(report):
        if "refused" in study:
            fail(f"{name}: the study was refused: {study['refused']}")
        for design, cell in common.cells_of(study):
            where = f"{name} {design['design']} {cell['scenario']}/{cell['point']}"
            counts, rates = cell["counts"], cell["rates"]
            if sum(rates[key]["count"] for key in OUTCOMES) != counts["run"]:
                fail(f"{where}: the outcomes do not add up to the replicates run")
            if sum(cell["failures"].values()) != counts["failed"]:
                fail(f"{where}: {counts['failed']} failures, {sum(cell['failures'].values())} named")
    # One set of fits, judged under several rules.
    for part, names in (("nested", ("empirical", "chi_square")), ("boundary", ("empirical", "chi_square_1", "mixture_0_1", "chi_square_2", "mixture_1_2")),
                        ("error", ("vuong", "aic", "bic"))):
        cells = [[(c["counts"]["run"], c["iterations"]) for _, c in common.cells_of(parts[part][name])
                  if part == "error" or c["scenario"] != "null" or name == names[0] or True]
                 for name in names]
        if any(other != cells[0] for other in cells[1:]):
            fail(f"{part}: a rule re-judged on the checkpoint ran other fits")
    site = parts["site"]["mapped"]
    if "refused" in site:
        fail(f"site: the mapped analysis failed whole: {site['refused']}")
    for cell in site["cells"]:
        expected = "null scenario" if cell["scenario"] == "null" else "not the subject"
        if cell["assessed"] or expected not in (cell["not_assessed"] or ""):
            fail(f"site: the mapped analysis did not refuse {cell['scenario']} for `{expected}`")
    refusal = parts["accelerators"]["error"]["parametric"].get("refused", "")
    if "no other statistic has that law" not in refusal:
        fail("the parametric accelerators did not refuse the non-nested pair by name")
    for row in common.accelerator_rows(report):
        if row["pair"] == "boundary" and row["method"] == "local" and "value" in row:
            fail("the local noncentrality assessed a variance on its boundary")
    if not parts["invariance"]["identical"]:
        fail(f"the study's report differs across thread counts or a resume: {parts['invariance']['digests']}")


# ----------------------------------------------------------------------------------------------
# Blocks


def threshold(design, name="reject_a_above"):
    return next(t for t in design["thresholds"] if t["name"] == name)


def simple_block(part):
    closed = part["closed_form"]
    rows = []
    for _, cell in common.cells_of(part["study"]):
        rate = cell["hypothesis"]
        expected = closed["level"] if rate["name"] == "type_one_error" else closed["power"]
        rows.append([cell["scenario"], rate["name"].replace("_", " "), rate["of"], g(expected, ".4f"), pct(rate)])
    return (f"Threshold {closed['threshold']:.4f} on `l_B - l_A` (per-subject squared distance "
            f"{closed['d2']:.4f}).\n\n"
            + table(["Generator", "Rate", "Replicates", "Closed form", "Study"], rows, left=2))


def nested_block(part):
    rows = []
    chi = {(d["design"], c["scenario"], c["point"]): c for d, c in common.cells_of(part["chi_square"])}
    for design, cell in common.cells_of(part["empirical"]):
        value = threshold(design)
        other = chi[(design["design"], cell["scenario"], cell["point"])]
        rows.append([design["design"], f"{cell['scenario']}/{cell['point']}",
                     f"{g(value.get('value'))} [{g(value.get('lower'))}, {g(value.get('upper'))}]",
                     cell["hypothesis"]["name"].replace("_", " "), pct(cell["hypothesis"]),
                     pct(other["hypothesis"]), cell["counts"]["failed"]])
    return table(["Design", "Cell", "Empirical 95% critical value", "Rate", "Empirical rule",
                  "Chi-square rule (3.841)", "Failed"], rows, left=2)


BOUNDARY_RULES = (("chi_square_2", "5.991 (chi-square 2)"), ("mixture_1_2", "5.138 (mixture 1:2)"),
                  ("chi_square_1", "3.841 (chi-square 1)"), ("mixture_0_1", "2.706 (mixture 0:1)"))


def boundary_block(part):
    rows = []
    others = {name: {(d["design"], c["scenario"]): c for d, c in common.cells_of(part[name])}
              for name, _ in BOUNDARY_RULES}
    for design, cell in common.cells_of(part["empirical"]):
        value, key = threshold(design), (design["design"], cell["scenario"])
        rows.append([design["design"], cell["scenario"],
                     f"{g(value.get('value'))} [{g(value.get('lower'))}, {g(value.get('upper'))}]",
                     cell["hypothesis"]["name"].replace("_", " "), pct(cell["hypothesis"]),
                     *(g(others[name][key]["hypothesis"]["rate"]) for name, _ in BOUNDARY_RULES),
                     cell["counts"]["failed"]])
    levels = []
    for design, cell in common.cells_of(part["empirical"], "null"):
        rate = cell["hypothesis"]
        low, high = common.binomial_region(rate["of"], 0.05)
        levels.append(f"{design['design']} {rate['count']}/{rate['of']} "
                      f"({'inside' if low <= rate['count'] <= high else 'outside'} [{low}, {high}])")
    return (table(["Design", "Cell", "Empirical 95% critical value", "Rate", "Empirical rule",
                   *(label for _, label in BOUNDARY_RULES), "Failed"], rows, left=2)
            + "\n\nThe empirical rule's rejections under A against the binomial region of 0.05: "
            + "; ".join(levels) + ".")


def confusion_rows(study, label=None):
    rows = []
    for design, cell in common.cells_of(study):
        rows.append([*(label or []), design["design"], f"{cell['scenario']}/{cell['point']}".replace("/declared", ""),
                     cell["counts"]["run"], *(g(cell["rates"][key]["rate"]) for key in OUTCOMES)])
    return rows


CONFUSION = ["Design", "Generator", "Replicates", "Prefer A", "Prefer B", "Indeterminate", "Failed"]


def error_block(part):
    rows = []
    for name in ("vuong", "aic", "bic"):
        rows += confusion_rows(part[name], [name])
    return table(["Rule", *CONFUSION], rows, left=3)


def overlap_block(part):
    study = part["study"]
    reasons = {}
    for _, cell in common.cells_of(study, "same_law"):
        for reason, count in cell["indeterminate_reasons"].items():
            reasons[reason] = reasons.get(reason, 0) + count
    text = table(CONFUSION, confusion_rows(study), left=2)
    if reasons:
        text += "\n\nUnder the same law, the indeterminate replicates by reason: " + ", ".join(
            f"`{reason}` {count}" for reason, count in sorted(reasons.items())) + "."
    return text


def endpoint_block(part):
    rows = []
    policies = [("joint log score", part["joint"])]
    policies += [(f"weights {name.replace('_', ' ')}", study) for name, study in part["weighted"].items()]
    policies += [(f"without {endpoint}", study) for endpoint, study in part["left_out"].items()]
    for label, study in policies:
        for _, cell in common.cells_of(study):
            rows.append([label, cell["counts"]["run"], *(g(cell["rates"][key]["rate"]) for key in OUTCOMES),
                         ", ".join(f"{k} {v}" for k, v in sorted(cell["failures"].items()))])
    joint = next(c for _, c in common.cells_of(part["joint"]))
    evidence = "; ".join(f"`{name}` {value['mean_delta']:+.1f} (lower under B in {value['favours_b']} of {value['of']})"
                         for name, value in joint.get("endpoints", {}).items())
    conflicts = joint.get("endpoint_conflicts") or {}
    return (table(["Policy", "Replicates", "Prefer A", "Prefer B", "Indeterminate", "Failed", "Failures"], rows)
            + f"\n\nMean endpoint terms `D_A - D_B` (conditional data NLL at each fit's joint mode) in the "
              f"joint analysis: {evidence}. The endpoints disagree in {conflicts.get('count')} of "
              f"{conflicts.get('of')} replicates.")


def site_block(part):
    text = table(CONFUSION, confusion_rows(part["study"]), left=2)
    refusals = "\n".join(f"- `{cell['scenario']}`: {cell['not_assessed']}" for cell in part["mapped"]["cells"])
    return text + "\n\nThe mapped analysis of the same pair:\n\n" + refusals


def accelerators_block(report):
    rows = []
    for row in common.accelerator_rows(report):
        value = g(row.get("value"))
        if row["method"] == "estimated" and "value" in row:
            value += f" [{row['lower']:.3f}, {row['upper']:.3f}]"
        if row["method"] == "mapped" and row.get("standard_error") is not None:
            value += f" (se {row['standard_error']:.3f})"
        rows.append([row["pair"], row["design"], f"{row['scenario']}/{row['point']}".replace("/declared", ""),
                     row["method"], pct({"rate": row["study"], "lower": row["study_lower"], "upper": row["study_upper"]}),
                     value, g(row.get("error"), "+.3f"),
                     "" if row.get("fits") is None else f"{row['fits']} / {row['study_fits']}",
                     "" if row.get("iterations") is None else f"{row['iterations']} / {row['study_iterations']}",
                     (row.get("not_assessed") or "")[:90]])
    return table(["Pair", "Design", "Cell", "Method", "Study", "Accelerator", "Error", "Fits", "Iterations",
                  "Not assessed"], rows, left=4)


def accelerator_gate_block(report, protocol):
    gate = protocol["accelerators"]["gate"]
    rows = [[method, value["easy_cells"], value["assessed"], ", ".join(value["pairs_assessed"]),
             g(value["share"], ".2f"), g(value["max_abs_error"]),
             "" if value["min_fit_saving"] is None else
             ("no fit" if value["min_fit_saving"] == float("inf") else f"{value['min_fit_saving']:.0f}x"),
             "passes" if value["passes"] else "does not pass"]
            for method, value in common.accelerator_gates(report, protocol).items()]
    return (f"Gate: within {gate['max_abs_error']} of the study in at least "
            f"{gate['min_share_of_easy_cells']:.0%} of the easy cells it assesses, at {gate['min_fit_saving']:.0f} "
            "times fewer fits.\n\n"
            + table(["Method", "Easy cells", "Assessed", "Pairs", "Share within", "Largest error",
                     "Fit saving", "Gate"], rows))


def geometry_block(report, protocol):
    correlations = common.geometry_correlations(report)
    names = list(correlations)
    rows = []
    for group, keys in (("diagnostic", common.DIAGNOSTICS), ("baseline", common.BASELINES)):
        for key in keys:
            rows.append([key.replace("_", " "), group,
                         *(g(correlations[name][f"{group}s"].get(key), "+.2f" if group == "diagnostic" else ".2f")
                           for name in names)])
    gates = common.geometry_gates(report, protocol)
    gate = protocol["geometry"]["gate"]
    passed = [key for key, value in gates["diagnostics"].items() if value["passes"]]
    designs = {name: series["designs"] for name, series in correlations.items()}
    text = (f"Spearman's rank correlation with the study's rate across the designs "
            f"({', '.join(f'{name}: {count}' for name, count in designs.items())}); signed for a diagnostic, "
            "absolute for a baseline. Blank: the quantity is missing on at least one design of the series "
            "(an information matrix that is not positive definite on the sparse schedule, a large fit that "
            "did not converge, a tested direction of a pair that is not nested) or is the same on all of "
            "them, and so ranks nothing.\n\n"
            + table(["Quantity", "Kind", *names], rows, left=2)
            + f"\n\nGate: at least {gate['min_spearman']} on every series and "
              f"{gate['min_margin_over_best_baseline']} above the best baseline on one. ")
    text += ("Met by: " + ", ".join(f"`{key}`" for key in passed) + "." if passed
             else "No diagnostic meets it.")
    return text


def findings_block(report, protocol):
    """The numbers the page's conclusions rest on, read from the report."""
    rows = common.accelerator_rows(report)
    gates = common.accelerator_gates(report, protocol)
    geometry = common.geometry_gates(report, protocol)
    lines = []
    for method in ("mapped", "estimated", "local"):
        small = [abs(r["error"]) for r in rows
                 if r["method"] == method and r["pair"] == "nested" and r["design"].startswith("n12_")
                 and r.get("error") is not None]
        boundary = [r["error"] for r in rows
                    if r["method"] == method and r["pair"] == "boundary" and r.get("error") is not None]
        refused = sum(1 for r in rows if r["method"] == method and r.get("error") is None)
        text = (f"- `{method}`: {'passes' if gates[method]['passes'] else 'does not pass'} its gate; "
                f"largest error on the nested pair at 12 subjects {max(small):.3f}" if small else
                f"- `{method}`: {'passes' if gates[method]['passes'] else 'does not pass'} its gate")
        if boundary:
            text += f"; on the boundary pair {min(boundary):+.3f} to {max(boundary):+.3f}"
        lines.append(text + f"; not assessed in {refused} of {sum(1 for r in rows if r['method'] == method)} cells.")
    for key, value in geometry["diagnostics"].items():
        if value["minimum"] is None:
            continue
        lines.append(f"- `{key}`: smallest correlation over its series {value['minimum']:+.2f}"
                     + ("" if value["covers_both_pairs"] else ", not defined on every series")
                     + (f", best margin over a baseline {value['best_margin']:+.2f}"
                        if value["best_margin"] is not None else "") + ".")
    return "\n".join(lines)


def reference_block(report):
    checks_ = common.reference_checks(report)
    rows = [["closed-form level and power inside the simple pair's intervals",
             "passes" if checks_["simple_level_and_power"]["passes"] else "fails"]]
    levels = checks_["nested_empirical_level"]
    detail = "; ".join(f"{row['design']} {row['count']}/{row['of']} in [{row['region'][0]}, {row['region'][1]}]"
                       for row in levels["designs"])
    rows.append([f"nested type-I error of the empirical rule inside the binomial region of 0.05 ({detail})",
                 "passes" if levels["passes"] else "fails"])
    invariance = checks_["invariance"]
    rows.append([f"one report at 1, 2 and 8 threads and resumed from {invariance['kept_lines']} of "
                 f"{invariance['lines']} checkpoint lines ({invariance['replicates']} replicates)",
                 "passes" if invariance["passes"] else "fails"])
    return table(["Reference check", "Result"], rows)


def figures_block(mode):
    return "\n\n".join(f"![{title}](assets/{asset_name(stem, 'png', mode)})" for stem, title in (
        ("operating-characteristics", "Critical values and power by design"),
        ("accelerators", "Accelerators against the study"),
        ("geometry", "Diagnostics against the study's power")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/model_discrimination"
    protocol_bytes = (layer / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    report = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    checks(report)
    parts, blocks = report["parts"], {}
    if args.mode == "full":
        if protocol["status"] != "frozen" or report.get("protocol_digest") != hashlib.sha256(protocol_bytes).hexdigest():
            fail("the full report was not computed under the frozen protocol")
        if report.get("working_tree_dirty"):
            fail("the full report was computed at a tree with uncommitted changes")
        decision = common.decide(report, protocol)
        blocks["stamp"] = (f"Computed at {evidence_provenance.describe(report)}, "
                           f"{report['wall_seconds']['total'] / 60:.0f} minutes.")
        blocks["outcome"] = (f"Outcome under the frozen protocol: **`{decision['outcome']}`**, "
                             f"{decision['text']}.")
        blocks["findings"] = findings_block(report, protocol)
    blocks["reference"] = reference_block(report)
    blocks["simple"] = simple_block(parts["simple"])
    blocks["nested"] = nested_block(parts["nested"])
    blocks["boundary"] = boundary_block(parts["boundary"])
    blocks["error"] = error_block(parts["error"])
    blocks["overlap"] = overlap_block(parts["overlap"])
    blocks["endpoint"] = endpoint_block(parts["endpoint"])
    blocks["site"] = site_block(parts["site"])
    blocks["accelerators"] = accelerators_block(report)
    blocks["accelerator_gate"] = accelerator_gate_block(report, protocol)
    blocks["geometry"] = geometry_block(report, protocol)
    blocks["figures"] = figures_block(args.mode)
    renderer = f"render_model_discrimination.py --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
