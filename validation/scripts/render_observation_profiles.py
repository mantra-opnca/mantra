"""Renders validation/observation_profiles/README.md's tables from reports/observation_profiles.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_observation_profiles.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Observation–prediction profiles (issue #327)"
RECIPE = "observation-profiles-evidence"


def yes(value):
    return "yes" if value else "no"


def num(value, digits=4):
    if value is None:
        return "—"
    if value == 0:
        return "0"
    if abs(value) < 1e-3:
        return f"{value:.1e}"
    return f"{value:.{digits}g}"


def summary_block(report):
    s, e = report["sparse_oral"], report["events"]
    m, o, c, f = report["multi_endpoint"], report["occasion"], report["covariate"], report["failure"]
    peaks_between = all(p["observation_before"] < p["grid_maximum_time"] < p["observation_after"] for p in s["peaks"])
    rows = [
        ["Trace at the fitted records against IPRED and PRED",
         f"{s['agreement']['individual']['records'] + s['agreement']['typical']['records']} records, largest relative gap "
         f"{num(max(a['max_relative_gap'] for a in s['agreement'].values()))} (bound {num(report['record_tolerance'])})"],
        ["Sampled peak between two observation times", f"{yes(peaks_between)} ({len(s['peaks'])} subjects)"],
        ["Bolus, infusion, reset and simultaneous-dose sides as stated", yes(all(
            (j["expected_jump"] is None or abs(j["jump"] - j["expected_jump"]) <= 1e-9 * max(1.0, abs(j["expected_jump"])))
            and (j["kind"] != "reset" or j["reset_to_zero"]) for j in e["sides"]))],
        ["Line groups spanning a boundary (events, occasion, series)",
         str(sum(e["crossing_groups"].values()) + o["crossing_groups"] + c["crossing_groups"])],
        ["Groups holding one subject and one endpoint (multi-endpoint)", yes(m["groups_with_one_subject_and_endpoint"])],
        ["Failed subject's probes kept, none drawn", f"{f['failed_rows_in_table']} kept, {f['failed_rows_with_value']} with a value"],
        ["`outputs --fit` rows equal the fit's own trace", yes(s["outputs_fit_rows_equal_bundle"])],
        ["`outputs --fit` rows at 1 and 4 threads", "identical" if s["outputs_fit_threads_invariant"] else "differ"],
        ["Figure from the bundle against the figure from its files", "same layers and tables" if s["same_as_bundle_figure"] else "differ"],
        ["Project plotset's recorded figure against the command's", "same layers and tables" if report["plotset"]["same_drawing"] else "differ"],
        ["Default `--curve-source record` figure against the committed one", "byte-identical" if report["default_unchanged"] else "differs"],
        ["Mismatches refused by name", str(len(report["refusals"]) + 3)],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def agreement_block(report):
    rows = []
    for curve, a in report["sparse_oral"]["agreement"].items():
        context = "conditional_modes" if curve == "individual" else "typical_for_subject"
        rows.append([f"{curve} (`{context}`)", a["against"], str(a["records"]), num(a["max_relative_gap"])])
    return table(["Curve", "Diagnostics value", "Records", "Largest relative gap"], ["---", "---", "---:", "---:"], rows)


def peaks_block(report):
    rows = []
    for p in report["sparse_oral"]["peaks"]:
        rows.append([f"`{p['subject']}`", f"{num(p['observation_before'])} and {num(p['observation_after'])}",
                     num(p["grid_maximum_time"]), num(p["grid_maximum"]), num(p["largest_record_ipred"])])
    return table(
        ["Subject", "Observations either side (h)", "Sampled-grid maximum at (h)", "Its value", "Largest IPRED at a record"],
        ["---", "---", "---:", "---:", "---:"], rows)


def sides_block(report):
    e = report["events"]
    rows = []
    for j in e["sides"]:
        rows.append([str(j["source_row"]), f"`{j['kind']}`", num(j["time"]), num(j["before"]), num(j["after"]),
                     num(j["jump"]), "—" if j["expected_jump"] is None else num(j["expected_jump"])])
    text = table(["Source row", "Record", "Time (h)", "Before", "After", "Jump", "Expected jump"],
                 ["---:", "---", "---:", "---:", "---:", "---:", "---:"], rows)
    return text + (
        f"\n\nThe expected jump of an IV bolus is its amount over V = {num(e['volume'])} L; an infusion start, "
        f"an oral dose and a reset's input are continuous in the concentration, and a reset ends at zero. "
        f"Segments drawn: {e['segments']['individual']} (individual), {e['segments']['typical']} (typical); "
        f"line groups holding probes on both sides of a boundary: {e['crossing_groups']['individual']} and "
        f"{e['crossing_groups']['typical']}.\n")


def structure_block(report):
    m, o, c = report["multi_endpoint"], report["occasion"], report["covariate"]
    variables = ", ".join(v["column"] for v in m["facet"]["variables"])
    rows = [
        ["Two endpoints, two subjects", f"panels by {variables} (free y); x in {m['x_unit']}, y in {m['y_unit']}",
         yes(m["groups_with_one_subject_and_endpoint"])],
        ["Occasions (`conditional_modes` of an occasion-level evaluation)",
         f"{len(o['occasions'])} occasions, changes at {', '.join(num(t) for t in o['occasion_change_times'])} h; {o['segments']} segments",
         yes(o["crossing_groups"] == 0)],
        ["A step series covariate (`WT`)",
         f"CL_i {num(c['cl_before'])} before and {num(c['cl_after'])} after {', '.join(num(t) for t in c['series_times'])} h",
         yes(c["crossing_groups"] == 0)],
    ]
    return table(["Fixture", "What the figure shows", "No line across a boundary"], ["---", "---", "---"], rows)


def failure_block(report):
    f = report["failure"]
    rows = [
        ["Subjects failed in the evaluation", ", ".join(f"`{s}`" for s in f["failed_subjects"])],
        ["Trace: failed subjects, failed rows, requested rows", f"{f['trace_failed_subjects']}, {f['trace_failed_rows']}, {f['trace_requested_rows']}"],
        ["Failed subject's probes in the figure's table (three endpoints)", f"{f['failed_rows_in_table']} of {f['failed_subject_rows_in_trace']}"],
        ["Of those, drawn with a value", str(f["failed_rows_with_value"])],
        ["Its panels naming the failure", f"{f['panels_naming_the_failure']}: {'; '.join(f['panel_notes'])}"],
    ]
    return table(["", ""], ["---", "---"], rows) + "\n\nThe figure's notes:\n\n" + "\n".join(f"- {n}" for n in f["notes"]) + "\n"


def refusals_block(report):
    labels = {
        "model": "Diagnostics of another model",
        "events": "Traces of other events",
        "subject": "A subject not in the events",
        "endpoint": "An endpoint no trace predicts",
        "missing_curve": "Both curves requested, one trace given",
        "record_source_option": "A trace option on the record source",
        "context_from_another_fit": "A typical trace of another fit",
    }
    rows = [[labels[k], v] for k, v in report["refusals"].items()]
    rows += [
        ["A curve not monotone in its x quantity", report["multi_endpoint"]["refusal_nonmonotone_x"]],
        ["Subjects and endpoints both overlaid", report["multi_endpoint"]["refusal_double_overlay"]],
        ["A time-varying series as an annotation", report["covariate"]["refusal_annotate_series"]],
        ["The figure built in a project plotset", f"valid: {yes(report['plotset']['valid'])}, outcome `{report['plotset']['outcome']}`"],
    ]
    return table(["Request", "Message"], ["---", "---"], rows)


def blocks(report):
    return {
        "summary": summary_block(report),
        "agreement": agreement_block(report),
        "peaks": peaks_block(report),
        "sides": sides_block(report),
        "structure": structure_block(report),
        "failure": failure_block(report),
        "refusals": refusals_block(report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "observation_profiles"
    report = json.loads((layer / "reports" / "observation_profiles.json").read_text())
    rendered = blocks(report)
    if args.check:
        check_readme_blocks(layer, "full", rendered, TITLE, RECIPE, "render_observation_profiles.py")
    else:
        splice_readme_blocks(layer, "full", rendered, TITLE, RECIPE)


if __name__ == "__main__":
    main()
