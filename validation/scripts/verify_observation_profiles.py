#!/usr/bin/env python3
"""Holds `validation/observation_profiles/README.md` to its report and figures (issue #327).

Every sentence of the page that states a result is asserted here, from the report and, where a
claim is about a figure, from the committed figure's own tables (read independently of the
builder): the trace agrees with the diagnostics report at the fitted records; the sampled peak lies
between two observation times and above every fitted-record IPRED; each jump has the size the dose
gives it; no line group holds probes on both sides of a boundary; every record state is drawn or
counted; a failed subject's probes are kept with no value; every mismatch is refused by name.

    python3 validation/scripts/verify_observation_profiles.py [ROOT]
"""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
STUDY = ROOT / "validation/observation_profiles"
report = json.loads((STUDY / "reports/observation_profiles.json").read_text())
failures = []


def check(condition, claim):
    if not condition:
        failures.append(claim)


def figure(name):
    return json.loads((STUDY / "figures" / f"{name}.figure.json").read_text())


def columns(fig, prefix):
    layer = next(l for l in fig["layers"] if l["name"].startswith(prefix))
    table = next(t for t in fig["tables"] if t["id"] == layer["table"])
    out = {}
    for c in table["columns"]:
        v = c["values"]
        if v["kind"] == "category":
            out[c["name"]] = [None if k is None else v["levels"][k] for k in v["codes"]]
        else:
            out[c["name"]] = v["data"]
    return layer, out


def crossings(cols, times):
    """Line groups with a drawn probe strictly before and strictly after one of `times`."""
    n = 0
    for t in times:
        left = {g for g, x, y in zip(cols["segment_group"], cols["x"], cols["y"]) if y is not None and x < t}
        right = {g for g, x, y in zip(cols["segment_group"], cols["x"], cols["y"]) if y is not None and x > t}
        n += len(left & right)
    return n


# -- the sparse oral fit
s = report["sparse_oral"]
tolerance = report["record_tolerance"]
for curve, a in s["agreement"].items():
    check(a["records"] >= 30, f"{curve}: the trace is compared at 30 or more fitted records")
    check(a["max_relative_gap"] <= tolerance, f"{curve}: the trace agrees with {a['against']} within {tolerance}")
check(s["agreement"]["individual"]["against"] == "IPRED" and s["agreement"]["typical"]["against"] == "PRED",
      "the individual curve is held to IPRED and the typical to PRED")
for p in s["peaks"]:
    check(p["observation_before"] < p["grid_maximum_time"] < p["observation_after"],
          f"{p['subject']}: the sampled peak lies between two observation times")
    check(p["grid_maximum"] > p["largest_record_ipred"],
          f"{p['subject']}: the sampled peak exceeds every fitted-record IPRED")
check(len(s["marked_maxima"]) == 2 * len(s["subjects"]), "a maximum is marked per subject and curve")
check(all(m["label"].endswith("not Cmax") for m in s["marked_maxima"]), "every marked maximum says it is not Cmax")
sparse = figure("sparse_oral")
names = [l["name"] for l in sparse["layers"]]
for name in ["individual curve (conditional_modes trace)", "typical curve (typical_for_subject trace)",
             "IPRED at fitted records (conditional modes)", "PRED at fitted records (random effects zero)",
             "sampled-grid maximum (not Cmax)"]:
    check(name in names, f"the sparse figure has the layer `{name}`")
check(not any(n in ("PRED", "IPRED", "individual prediction", "population prediction") for n in names),
      "no curve is called PRED or IPRED")
# The observation layers are the events' own values, by state; the missing record is counted.
events = json.loads((STUDY / "fixtures/sparse.events.json").read_text())
selected = [r for r in events["records"] if r["subject"] in s["subjects"]]
for state, kind in [("observed", "observation"), ("censored", "censored_observation"), ("excluded", "excluded_observation")]:
    _, cols = columns(sparse, state)
    want = sorted(r.get("value", r.get("lloq")) for r in selected if r["kind"] == kind)
    check(sorted(cols["y"]) == want, f"the {state} points are the events' own values")
    check(set(cols["origin"]) == {"record"}, f"the {state} rows are marked as records")
check(any(n == "1 missing records have no value and are not drawn" for n in sparse["notes"]), "the missing record is counted")
_, ind = columns(sparse, "individual curve")
check(set(ind["origin"]) == {"time_probe", "event_probe"}, "curve rows are marked as time or event probes")
check(set(ind["context"]) == {"conditional_modes"}, "the individual rows name their context")
check(s["probe_rows_drawn"] == s["probe_rows_requested"], "every requested probe row is in the figure's table")
check(s["same_as_bundle_figure"], "the figure from the bundle draws what the figure from its files draws")
check(s["outputs_fit_rows_equal_bundle"], "`outputs --fit` gives the fit's own rows")
check(s["outputs_fit_threads_invariant"], "`outputs --fit` gives the same rows at 1 and 4 threads")
check(s["outputs_fit_names_fit"] == {"objective": "LaplaceContinuous", "has_bundle_id": True, "has_digest": True},
      "`outputs --fit` names the fit")
check(s["objective"] == "LaplaceContinuous" and s["model_hash_is_fitted"], "the figure read from the bundle names the objective, and the figures the fitted model")
check(s["bundle_artifacts"] == ["output-trace-request.json", "output-traces.json", "output-trace-request-2.json", "output-traces-2.json"],
      "the fit's bundle holds both requests and both reports")

# -- doses, an infusion, a reset, simultaneous doses
e = report["events"]
for j in e["sides"]:
    if j["expected_jump"] is not None:
        check(abs(j["jump"] - j["expected_jump"]) <= 1e-9 * max(1.0, abs(j["expected_jump"])),
              f"row {j['source_row']} ({j['kind']}): the jump is {j['expected_jump']}")
    if j["kind"] == "reset":
        check(j["reset_to_zero"], "the reset ends at zero")
ties = [j for j in e["sides"] if j["time"] == 12.0]
check(len(ties) == 2 and ties[0]["after"] == ties[1]["before"], "after the first of the tied doses is before the second")
ev = figure("events")
for curve in ("individual", "typical"):
    _, cols = columns(ev, f"{curve} curve")
    check(crossings(cols, e["boundary_times"]) == 0, f"events, {curve}: no line group spans a boundary (from the figure)")
    check(e["crossing_groups"][curve] == 0, f"events, {curve}: the report counts no spanning group")
    check(e["segments"][curve] >= len(e["boundary_times"]) + 1, f"events, {curve}: a segment per interval between boundaries at least")
document = json.loads((STUDY / "fixtures/events.events.json").read_text())
observations = sum(1 for r in document["records"] if r["kind"] == "observation")
doses = sum(1 for r in document["records"] if r["kind"] == "dose")
check(e["observations_drawn"] == observations, "every observation of the event design is drawn")
check(any(n.startswith(f"records of the selected subjects: {observations} observed") and n.endswith(f"{doses} dose") for n in e["notes"]),
      "the event design's records are counted by state")

# -- endpoints, occasions, a series covariate
m = report["multi_endpoint"]
check([v["column"] for v in m["facet"]["variables"]] == ["subject", "endpoint"] and m["facet"]["scales"] == "free_y",
      "two subjects and two endpoints are panels on their own y scales")
check(m["groups_with_one_subject_and_endpoint"], "no line joins two subjects or two endpoints")
check(m["endpoints"] == ["DV_Metabolite", "DV_Parent"], "both endpoints are drawn")
check("is not monotone" in m["refusal_nonmonotone_x"], "a nonmonotone x is refused by name")
check("cannot both be overlaid" in m["refusal_double_overlay"], "overlaying both groups is refused")
check("path in time order" in m["path_note"], "a declared time-ordered path says so")
o = report["occasion"]
check(len(o["occasions"]) >= 2 and len(o["occasion_change_times"]) >= 1, "the occasion fixture changes occasion")
check(o["crossing_groups"] == 0, "no line spans an occasion change")
_, oc = columns(figure("occasion"), "individual curve")
check(crossings(oc, o["occasion_change_times"]) == 0, "no line spans an occasion change (from the figure)")
check(all(v == "ok" for v in oc["status"]), "every occasion probe evaluated")
c = report["covariate"]
check(c["cl_before"] != c["cl_after"], "the series step moves CL_i")
check(c["crossing_groups"] == 0, "no line spans the series step")
check("time-varying series" in c["refusal_annotate_series"], "a series is refused as an annotation")

# -- a failing subject
f = report["failure"]
check(f["failed_subjects"] and f["trace_failed_subjects"] == len(f["failed_subjects"]), "the trace counts the failed subject")
check(f["failed_rows_in_table"] == f["failed_subject_rows_in_trace"] > 0, "every probe of the failed subject is kept")
check(f["failed_rows_with_value"] == 0, "no probe of the failed subject is drawn")
check(any("failed in the conditional_modes trace" in n for n in f["notes"]), "the failure is named")
check(f["panels_naming_the_failure"] == 3, "each of the failed subject's three panels names the failure")

# -- refusals and the default
r = report["refusals"]
for key, words in [("model", "the diagnostics report is of model"), ("events", "not the given events"),
                   ("subject", "has no record in the events"), ("endpoint", "predicts no endpoint `PD`"),
                   ("missing_curve", "never replaced by the other"), ("record_source_option", "is read with `--curve-source trace`"),
                   ("context_from_another_fit", "of model")]:
    check(words in r[key], f"refusal `{key}` names it")
check(report["default_unchanged"], "the default record figure is byte-identical to the committed one")
check(report["plotset"] == {"valid": True, "outcome": "written", "same_drawing": True}, "the plotset draws the command's figure")
for name in report["figures"]:
    check((STUDY / "assets" / f"{name}.png").is_file(), f"{name} is rendered")

if failures:
    for claim in failures:
        print(f"FAIL: {claim}")
    sys.exit(1)
print(f"verify_observation_profiles: every claim holds ({len(report['figures'])} figures)")
