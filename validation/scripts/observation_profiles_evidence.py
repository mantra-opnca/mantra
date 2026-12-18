#!/usr/bin/env python3
"""The observation–prediction profile evidence of issue #327 (`validation/observation_profiles/README.md`).

Writes the fixtures (a sparse oral design cut from the basic population, a dose/infusion/reset/
simultaneous-dose design, and the output-trace requests), then runs the release binary: a fit of
the sparse design that writes an individual (`conditional_modes`) and a typical
(`typical_for_subject`) trace into its bundle, `mantra outputs --fit` on that bundle at 1 and 4
threads, traces and diagnostics of the event, multi-endpoint, occasion, time-varying-covariate and
failing-subject fixtures, and `mantra plot observations --curve-source trace` on each. Every figure is
held to what the README states by `verify_observation_profiles.py`; the numbers it states are in
`validation/observation_profiles/reports/observation_profiles.json`, the figures under `figures/`
and their light-theme renderings under `assets/`.

Figures are built from files copied out of the fit's bundle, never from the bundle itself: a
bundle's id is new every run and a figure names it. The figure built from the bundle is compared to
the one built from the files layer by layer and table by table instead.

    python3 validation/scripts/observation_profiles_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

STUDY = "validation/observation_profiles"
SCHEMA = "mantra.output-trace-request/v1alpha1"
SPARSE_TIMES = {0.25, 8.0, 12.0, 24.0}
# Trace values at a record against the diagnostics report's PRED/IPRED there: both are the same
# kernel at the same point, so they agree to rounding (a relative bound, the larger of the two).
RECORD_TOLERANCE = 1e-9


def dump(value):
    return (json.dumps(value, indent=2) + "\n").encode()


class Mantra:
    def __init__(self, binary, root):
        self.binary = str(binary)
        self.root = root

    def run(self, *args):
        completed = subprocess.run([self.binary, *map(str, args)], cwd=self.root, capture_output=True, text=True)
        if completed.returncode != 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} failed: {completed.stderr.strip()}")
        return completed.stdout

    def refused(self, *args):
        completed = subprocess.run([self.binary, *map(str, args)], cwd=self.root, capture_output=True, text=True)
        if completed.returncode == 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} was not refused")
        lines = completed.stderr.strip().splitlines() or [""]
        return lines[-1].removeprefix("Error: ").strip()


# ------------------------------------------------------------------ fixtures

def request(context, schedule, quantities):
    ctx = {"kind": context}
    if context == "conditional_modes":
        ctx["source"] = "population_evaluation"
    return {"schema_version": SCHEMA, "context": ctx, "schedule": schedule, "row_quantities": quantities}


def endpoint(qid, endpoint_id):
    return {"id": qid, "source": {"kind": "endpoint_prediction", "endpoint": endpoint_id}}


def profile_schedule(start, end, step, boundaries):
    """A dense grid, both sides of every boundary record, and every observation-class record."""
    members = [{"kind": "grid", "start": start, "end": end, "step": step, "event_side": "after"}]
    for side in ("before", "after"):
        members.append({"kind": "events", "selector": {"record_classes": boundaries}, "record_side": side})
    members.append({"kind": "events", "selector": {"record_classes": ["observation"]}, "record_side": "after"})
    return {"kind": "union", "schedules": members}


def sparse_events(root):
    """The basic population cut to four sampling times that miss the absorption peak (near 1.8 h),
    with one subject's records turned into the other observation states."""
    document = json.loads((root / "validation/basic/fixtures/simple_population.events.json").read_text())
    records = []
    for r in document["records"]:
        if r["kind"] == "observation" and r["time"] not in SPARSE_TIMES:
            continue
        r = dict(r)
        if r["subject"] == "simple-02" and r["kind"] == "observation" and r["time"] == 12.0:
            r = {k: v for k, v in r.items() if k not in ("value",)}
            r.update({"kind": "excluded_observation", "value": document_value(document, r), "reason": "assay rerun"})
        records.append(r)
    row = 1000
    for time, kind in [(4.0, {"kind": "missing_observation"}), (36.0, {"kind": "censored_observation", "lloq": 0.05})]:
        records.append({"subject": "simple-02", "time": time, "order": None, "source_row": row, **kind})
        row += 1
    document["records"] = records
    return document


def document_value(document, record):
    for r in document["records"]:
        if r["subject"] == record["subject"] and r["source_row"] == record["source_row"]:
            return r["value"]
    raise SystemExit("no value")


def event_design():
    """One subject: an IV bolus, an IV infusion, a reset, two simultaneous boluses in a declared
    order, and an oral dose, each followed by observations."""
    def rec(time, row, order=None, **kind):
        return {"subject": "E1", "time": time, "order": order, "source_row": row, **kind}

    records = [
        rec(0.0, 0, 0, kind="dose", administration="iv", amount=100.0),
        rec(1.0, 1, kind="observation", value=4.0),
        rec(3.0, 2, kind="observation", value=2.0),
        rec(4.0, 3, 0, kind="dose", administration="iv", amount=100.0, rate=50.0, duration=2.0),
        rec(5.0, 4, kind="observation", value=3.0),
        rec(7.0, 5, kind="observation", value=3.5),
        rec(10.0, 6, 0, kind="reset"),
        rec(11.0, 7, kind="observation", value=0.01),
        rec(12.0, 8, 0, kind="dose", administration="iv", amount=50.0),
        rec(12.0, 9, 1, kind="dose", administration="iv", amount=50.0),
        rec(13.0, 10, kind="observation", value=4.0),
        rec(16.0, 11, 0, kind="dose", administration="extravascular", amount=100.0),
        rec(17.0, 12, kind="observation", value=3.0),
        rec(20.0, 13, kind="observation", value=4.0),
    ]
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }


def write_fixtures(root):
    fixtures = root / STUDY / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    out = {}

    def put(name, value):
        path = fixtures / name
        path.write_bytes(dump(value))
        out[name] = path.relative_to(root)

    put("sparse.events.json", sparse_events(root))
    dose = ["dose"]
    for context, name in [("conditional_modes", "sparse_individual"), ("typical_for_subject", "sparse_typical")]:
        put(f"{name}.request.json", request(context, profile_schedule(0.0, 36.0, 0.2, dose), [endpoint("conc", "DV")]))
    put("events.events.json", event_design())
    boundaries = ["dose", "infusion_start", "infusion_stop", "reset"]
    for context, name in [("conditional_modes", "events_individual"), ("typical_for_subject", "events_typical")]:
        put(f"{name}.request.json", request(context, profile_schedule(0.0, 24.0, 0.1, boundaries), [endpoint("conc", "DV")]))
    put("multi_endpoint_typical.request.json", request(
        "typical_for_subject", profile_schedule(0.0, 24.0, 0.25, dose),
        [endpoint("parent", "DV_Parent"), endpoint("metabolite", "DV_Metabolite")]))
    put("occasion_individual.request.json", request(
        "conditional_modes", profile_schedule(0.0, 72.0, 0.25, dose), [endpoint("conc", "DV")]))
    series = profile_schedule(0.0, 24.0, 0.2, ["dose", "series_event"])
    put("covariate_typical.request.json", request(
        "typical_for_subject", series,
        [{"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}, endpoint("conc", "DV")]))
    put("failure_individual.request.json", request(
        "conditional_modes", profile_schedule(0.0, 24.0, 0.25, dose),
        [endpoint("parent", "DV_Parent"), endpoint("metabolite", "DV_Metabolite"), endpoint("parent_b", "DV_Parent_B")]))
    return out


# ------------------------------------------------------------------ reading figures and traces

def layer_table(figure, name_prefix):
    layer = next((l for l in figure["layers"] if l["name"].startswith(name_prefix)), None)
    if layer is None:
        return None, None
    table = next(t for t in figure["tables"] if t["id"] == layer["table"])
    return layer, {c["name"]: c["values"] for c in table["columns"]}


def column(values, row):
    kind = values["kind"]
    if kind == "number" or kind == "text":
        return values["data"][row]
    code = values["codes"][row]
    return None if code is None else values["levels"][code]


def rows_of(columns):
    n = len(columns["x"]["data"])
    return [{name: column(values, r) for name, values in columns.items()} for r in range(n)]


def curve_rows(figure, curve):
    name = {"individual": "individual curve", "typical": "typical curve"}[curve]
    _, columns = layer_table(figure, name)
    return rows_of(columns) if columns else []


def value_of(row, qid):
    for v in row["values"]:
        if v["id"] == qid:
            return v
    return None


def same_drawing(a, b):
    """Two figures draw the same layers from the same tables (provenance and notes aside)."""
    strip = lambda f: (f["layers"], f["tables"], f.get("facet"), f.get("fill"), f["x"], f["y"])
    return strip(a) == strip(b)


def boundary_isolation(rows, boundaries):
    """For every boundary time, no line group holds probes strictly on both sides of it."""
    crossings = 0
    for t in boundaries:
        left = {r["segment_group"] for r in rows if r["y"] is not None and r["x"] < t}
        right = {r["segment_group"] for r in rows if r["y"] is not None and r["x"] > t}
        crossings += len(left & right)
    return crossings


def relative_gap(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ------------------------------------------------------------------ the study

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default=None)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    binary = Path(arguments.binary) if arguments.binary else root / "target/release/mantra"
    mantra = Mantra(binary, root)
    study = root / STUDY
    for sub in ("reports", "figures", "assets"):
        (study / sub).mkdir(parents=True, exist_ok=True)
    scratch = root / "target/observation-profiles"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    fx = write_fixtures(root)
    figures = {}
    report = {"schema_version": "mantra.validation/observation-profiles/v1", "record_tolerance": RECORD_TOLERANCE}

    def figure(name, *args):
        path = study / "figures" / f"{name}.figure.json"
        mantra.run("plot", "observations", *args, "--output", path.relative_to(root))
        figures[name] = json.loads(path.read_text())
        return figures[name]

    # -------------------------------------------------- A: the sparse oral fit
    model = "validation/basic/fixtures/simple_initial.model.json"
    events = fx["sparse.events.json"]
    bundle = scratch / "sparse_fit"
    mantra.run("fit", model, events, "--max-iterations", "40", "--no-uncertainty", "--threads", "1",
               "--output-trace-request", fx["sparse_individual.request.json"],
               "--output-trace-request", fx["sparse_typical.request.json"], "--bundle", bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    kinds = [(a["path"], a["kind"]) for a in manifest["artifacts"]]
    files = {name: scratch / f"sparse_{name}" for name in ("diagnostics.json", "output-traces.json", "output-traces-2.json")}
    for name, path in files.items():
        shutil.copyfile(bundle / name, path)
    individual = json.loads(files["output-traces.json"].read_text())
    typical = json.loads(files["output-traces-2.json"].read_text())
    diagnostics = json.loads(files["diagnostics.json"].read_text())
    subjects = ["simple-01", "simple-02"]
    common = ["--diagnostics", files["diagnostics.json"], "--curve-source", "trace",
              "--trace", files["output-traces.json"], "--trace", files["output-traces-2.json"]]
    for s in subjects:
        common += ["--subject", s]
    sparse = figure("sparse_oral", events, *common, "--record-predictions", "--mark-sampled-maximum")
    # The same figure read straight from the verified bundle.
    from_bundle = scratch / "sparse_from_bundle.figure.json"
    args = [bundle, "--diagnostics", bundle, "--curve-source", "trace", "--trace", bundle,
            "--record-predictions", "--mark-sampled-maximum"]
    for s in subjects:
        args += ["--subject", s]
    mantra.run("plot", "observations", *args, "--output", from_bundle)
    bundle_figure = json.loads(from_bundle.read_text())

    # Trace values at the fitted records against the report's IPRED and PRED.
    residual = {(r["subject"], r["source_row"]): r for r in diagnostics["residuals"]}
    agreement = {}
    for curve, trace, key in [("individual", individual, "ipred"), ("typical", typical, "pred")]:
        gaps, n = [], 0
        for row in trace["rows"]:
            if row["origin"] != "event" or (row["subject"], row.get("source_row")) not in residual:
                continue
            value = value_of(row, "conc")
            target = residual[(row["subject"], row["source_row"])][key]
            if value["status"] == "ok" and target is not None:
                gaps.append(relative_gap(value["value"], target))
                n += 1
        agreement[curve] = {"records": n, "max_relative_gap": max(gaps), "against": key.upper()}
    # The sampled peak between two observation times.
    peaks = []
    for s in subjects:
        rows = [r for r in individual["rows"] if r["subject"] == s and r["origin"] == "time"]
        best = max(rows, key=lambda r: value_of(r, "conc")["value"])
        observed = sorted(r["time"] for r in diagnostics["residuals"]
                          if r["subject"] == s and r["record_state"] == "observed")
        record_ipred = [r["ipred"] for r in diagnostics["residuals"] if r["subject"] == s and r["ipred"] is not None]
        before = max([t for t in observed if t < best["time"]], default=None)
        after = min([t for t in observed if t > best["time"]], default=None)
        peaks.append({
            "subject": s, "grid_maximum": value_of(best, "conc")["value"], "grid_maximum_time": best["time"],
            "observation_before": before, "observation_after": after,
            "largest_record_ipred": max(record_ipred),
            "grid_step": 0.2,
        })
    _, maxima = layer_table(sparse, "sampled-grid maximum")
    marked = rows_of(maxima)
    # `outputs --fit` on the bundle: the same rows, at 1 and at 4 threads.
    outputs = {}
    for name, req in [("individual", fx["sparse_individual.request.json"]), ("typical", fx["sparse_typical.request.json"])]:
        for threads in (1, 4):
            path = scratch / f"outputs_{name}_{threads}.json"
            mantra.run("outputs", model, events, req, "--fit", bundle, "--threads", threads, "--output", path)
            outputs[(name, threads)] = json.loads(path.read_text())
    fit_record = outputs[("individual", 1)]["provenance"].get("fit", {})
    sparse_layers = {l["name"]: l["role"] for l in sparse["layers"]}
    individual_rows = curve_rows(sparse, "individual")
    report["sparse_oral"] = {
        "subjects": subjects,
        "bundle_artifacts": [path for path, kind in kinds if kind.startswith("output_trace")],
        "agreement": agreement,
        "peaks": peaks,
        "marked_maxima": [{"subject": r["subject"], "x": r["x"], "y": r["y"], "context": r["context"], "label": r["label"]} for r in marked],
        "layers": sparse_layers,
        "notes": sparse["notes"],
        "probe_rows_drawn": len(individual_rows),
        "probe_rows_requested": sum(1 for r in individual["rows"] if r["subject"] in subjects),
        "record_rows": {name: len(rows_of(cols)) for name, cols in
                        ((l["name"], layer_table(sparse, l["name"])[1]) for l in sparse["layers"]) if name in ("observed", "censored", "excluded")},
        "same_as_bundle_figure": same_drawing(sparse, bundle_figure),
        "outputs_fit_rows_equal_bundle": all(
            outputs[(name, 1)]["rows"] == trace["rows"] for name, trace in [("individual", individual), ("typical", typical)]),
        "outputs_fit_threads_invariant": all(
            outputs[(name, 1)]["rows"] == outputs[(name, 4)]["rows"] for name in ("individual", "typical")),
        "outputs_fit_names_fit": {"objective": fit_record.get("objective"), "has_bundle_id": "bundle_id" in fit_record,
                                  "has_digest": str(fit_record.get("digest", "")).startswith("sha256:")},
        "objective": bundle_figure["provenance"].get("objective"),
        "model_hash_is_fitted": sparse["provenance"].get("model_semantic_hash") == individual["model_hash"] == diagnostics["model_hash"],
    }

    # -------------------------------------------------- B: doses, an infusion, a reset, a tie
    ev_model = "fixtures/one_compartment_multi_route.model.json"
    ev_events = fx["events.events.json"]
    evaluation = scratch / "events_evaluation.json"
    mantra.run("evaluate-population", ev_model, ev_events, "--output", evaluation)
    ev_diag = scratch / "events_diagnostics.json"
    mantra.run("diagnostics", ev_model, ev_events, "--output", ev_diag)
    ev_typical = scratch / "events_typical.trace.json"
    ev_individual = scratch / "events_individual.trace.json"
    mantra.run("outputs", ev_model, ev_events, fx["events_typical.request.json"], "--output", ev_typical)
    mantra.run("outputs", ev_model, ev_events, fx["events_individual.request.json"], "--evaluation", evaluation, "--output", ev_individual)
    ev = figure("events", ev_events, "--diagnostics", ev_diag, "--curve-source", "trace", "--trace", ev_individual,
                "--trace", ev_typical, "--subject", "E1", "--record-predictions")
    ev_trace = json.loads(ev_typical.read_text())
    package = json.loads((root / ev_model).read_text())["scientific_model"]
    volume = next(p["value"] for p in package["parameters"] if p["id"] == "V")
    sides = {}
    for row in ev_trace["rows"]:
        if row["origin"] == "event" and row["event_kind"] != "observed":
            sides.setdefault((row["source_row"], row["event_kind"], row["time"]), {})[row["side"]] = value_of(row, "conc")["value"]
    jumps = []
    for (source_row, kind, time), pair in sorted(sides.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        record = next(r for r in json.loads((root / ev_events).read_text())["records"] if r["source_row"] == source_row)
        expected = None
        if kind in ("dose", "bolus_dose") and record.get("administration") == "iv" and "rate" not in record:
            expected = record["amount"] / volume
        elif kind in ("infusion_start", "infusion_stop") or (kind == "dose" and "rate" in record):
            expected = 0.0
        elif kind == "extravascular_dose" or record.get("administration") == "extravascular":
            expected = 0.0
        jumps.append({"source_row": source_row, "kind": kind, "time": time, "before": pair.get("before"),
                      "after": pair.get("after"), "jump": pair["after"] - pair["before"], "expected_jump": expected,
                      "reset_to_zero": kind == "reset" and abs(pair["after"]) == 0.0})
    boundary_times = sorted({j["time"] for j in jumps})
    ev_rows = {c: curve_rows(ev, c) for c in ("individual", "typical")}
    document = json.loads((root / ev_events).read_text())
    state_counts = {}
    for r in document["records"]:
        state_counts[r["kind"]] = state_counts.get(r["kind"], 0) + 1
    report["events"] = {
        "volume": volume,
        "sides": jumps,
        "crossing_groups": {c: boundary_isolation(rows, boundary_times) for c, rows in ev_rows.items()},
        "segments": {c: len({r["segment_group"] for r in rows}) for c, rows in ev_rows.items()},
        "boundary_times": boundary_times,
        "record_counts": state_counts,
        "notes": ev["notes"],
        "observations_drawn": len(rows_of(layer_table(ev, "observed")[1])),
    }

    # -------------------------------------------------- C: endpoints, occasions, a series covariate
    me_model = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json"
    me_events = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
    me_trace = scratch / "multi_endpoint_typical.trace.json"
    mantra.run("outputs", me_model, me_events, fx["multi_endpoint_typical.request.json"], "--output", me_trace)
    me_subjects = sorted({r["subject"] for r in json.loads((root / me_events).read_text())["records"]})[:2]
    me_args = [me_events, "--curve-source", "trace", "--trace", me_trace, "--curve", "typical"]
    for s in me_subjects:
        me_args += ["--subject", s]
    me = figure("multi_endpoint", *me_args)
    me_rows = curve_rows(me, "typical")
    against = figure("multi_endpoint_path", me_events, "--curve-source", "trace", "--trace", me_trace,
                     "--curve", "typical", "--subject", me_subjects[0], "--endpoint", "DV_Metabolite",
                     "--x-quantity", "parent", "--x-path", "time-ordered")
    refusal_x = mantra.refused("plot", "observations", me_events, "--curve-source", "trace", "--trace", me_trace,
                               "--curve", "typical", "--subject", me_subjects[0], "--endpoint", "DV_Metabolite",
                               "--x-quantity", "parent")
    refusal_overlay = mantra.refused("plot", "observations", *me_args, "--layout", "overlay", "--subject-layout", "overlay")
    report["multi_endpoint"] = {
        "subjects": me_subjects,
        "facet": me.get("facet"),
        "groups_with_one_subject_and_endpoint": all(
            len({(r["subject"], r["endpoint"]) for r in me_rows if r["segment_group"] == g}) == 1 for g in {r["segment_group"] for r in me_rows}),
        "endpoints": sorted({r["endpoint"] for r in me_rows}),
        "y_unit": me["y"].get("unit"),
        "x_unit": me["x"].get("unit"),
        "layer_names": [l["name"] for l in me["layers"]],
        "refusal_nonmonotone_x": refusal_x,
        "refusal_double_overlay": refusal_overlay,
        "path_note": next(n for n in against["notes"] if "path in time order" in n),
    }

    oc_model = "validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    oc_events = "validation/iov_lumped_eta/fixtures/population.events.json"
    oc_eval = scratch / "occasion_evaluation.json"
    mantra.run("evaluate-population", oc_model, oc_events, "--output", oc_eval)
    oc_trace_path = scratch / "occasion_individual.trace.json"
    mantra.run("outputs", oc_model, oc_events, fx["occasion_individual.request.json"], "--evaluation", oc_eval, "--output", oc_trace_path)
    oc_trace = json.loads(oc_trace_path.read_text())
    oc_subject = oc_trace["rows"][0]["subject"]
    oc = figure("occasion", oc_events, "--curve-source", "trace", "--trace", oc_trace_path, "--curve", "individual",
                "--subject", oc_subject)
    oc_rows = curve_rows(oc, "individual")
    probes = sorted((r for r in oc_trace["rows"] if r["subject"] == oc_subject), key=lambda r: (r["time"], r["requested_row"]))
    changes = sorted({b["time"] for a, b in zip(probes, probes[1:])
                      if a.get("occasion") != b.get("occasion") and a["time"] < b["time"]})
    report["occasion"] = {
        "subject": oc_subject,
        "occasions": sorted({r.get("occasion") for r in probes if r.get("occasion") is not None}),
        "occasion_change_times": changes,
        "crossing_groups": boundary_isolation(oc_rows, changes),
        "segments": len({r["segment_group"] for r in oc_rows}),
    }

    cv_model = "validation/covariates_time_varying/fixtures/initial_covariate_step_forward.model.json"
    cv_events = "validation/covariates_time_varying/fixtures/population_series.events.json"
    cv_trace_path = scratch / "covariate_typical.trace.json"
    mantra.run("outputs", cv_model, cv_events, fx["covariate_typical.request.json"], "--output", cv_trace_path)
    cv_trace = json.loads(cv_trace_path.read_text())
    cv_doc = json.loads((root / cv_events).read_text())
    cv_subject = cv_doc["records"][0]["subject"]
    series_times = sorted(r["time"] for r in cv_doc["records"] if r["subject"] == cv_subject and r["kind"] == "series_event" and r["time"] > 0)
    cv = figure("covariate", cv_events, "--curve-source", "trace", "--trace", cv_trace_path, "--curve", "typical",
                "--subject", cv_subject)
    cv_rows = curve_rows(cv, "typical")
    cl_sides = {}
    for row in cv_trace["rows"]:
        if row["subject"] == cv_subject and row["origin"] == "event" and row["event_kind"] == "series_event" and row["time"] > 0:
            cl_sides[row["side"]] = value_of(row, "cl")["value"]
    refusal_series = mantra.refused("plot", "observations", cv_events, "--curve-source", "trace", "--trace", cv_trace_path,
                                    "--curve", "typical", "--subject", cv_subject, "--annotate-covariate", "WT")
    report["covariate"] = {
        "subject": cv_subject,
        "series_times": series_times,
        "cl_before": cl_sides.get("before"),
        "cl_after": cl_sides.get("after"),
        "crossing_groups": boundary_isolation(cv_rows, series_times),
        "refusal_annotate_series": refusal_series,
    }

    # -------------------------------------------------- D: a failing subject
    fl_model = "validation/multi_endpoint_likelihood_contributions/fixtures/three_endpoint.model.json"
    fl_events = "validation/multi_endpoint_likelihood_contributions/fixtures/with_failing_subject.events.json"
    fl_eval = scratch / "failure_evaluation.json"
    mantra.run("evaluate-population", fl_model, fl_events, "--capture-failures", "--output", fl_eval)
    failed_subjects = [f["subject"] for f in json.loads(fl_eval.read_text()).get("failures", [])]
    fl_trace_path = scratch / "failure_individual.trace.json"
    mantra.run("outputs", fl_model, fl_events, fx["failure_individual.request.json"], "--evaluation", fl_eval, "--output", fl_trace_path)
    fl_trace = json.loads(fl_trace_path.read_text())
    good = next(r["subject"] for r in fl_trace["rows"] if r["subject"] not in failed_subjects)
    fl = figure("failure", fl_events, "--curve-source", "trace", "--trace", fl_trace_path, "--curve", "individual",
                "--subject", good, "--subject", failed_subjects[0])
    fl_rows = curve_rows(fl, "individual")
    report["failure"] = {
        "failed_subjects": failed_subjects,
        "trace_failed_subjects": fl_trace["failed_subjects"],
        "trace_failed_rows": fl_trace["failed_rows"],
        "trace_requested_rows": fl_trace["requested_rows"],
        "failed_rows_in_table": sum(1 for r in fl_rows if r["subject"] == failed_subjects[0] and r["status"] == "failed"),
        "failed_rows_with_value": sum(1 for r in fl_rows if r["subject"] == failed_subjects[0] and r["y"] is not None),
        "failed_subject_rows_in_trace": sum(1 for r in fl_trace["rows"] if r["subject"] == failed_subjects[0]) * 3,
        "notes": [n for n in fl["notes"] if "failed" in n or "no value" in n],
        "panel_notes": sorted({n["text"] for n in fl.get("panel_notes", [])}),
        "panels_naming_the_failure": sum(1 for n in fl.get("panel_notes", []) if failed_subjects[0] in n["text"]),
    }

    # -------------------------------------------------- refusals by name
    report["refusals"] = {
        "model": mantra.refused("plot", "observations", events, "--diagnostics", ev_diag, "--curve-source", "trace",
                                "--trace", files["output-traces.json"], "--curve", "individual", "--subject", "simple-01"),
        "events": mantra.refused("plot", "observations", ev_events, "--curve-source", "trace", "--trace",
                                 files["output-traces.json"], "--curve", "individual", "--subject", "simple-01"),
        "subject": mantra.refused("plot", "observations", events, *common[:8], "--subject", "simple-99"),
        "endpoint": mantra.refused("plot", "observations", events, *common, "--endpoint", "PD"),
        "missing_curve": mantra.refused("plot", "observations", events, "--curve-source", "trace", "--trace",
                                        files["output-traces-2.json"], "--subject", "simple-01"),
        "record_source_option": mantra.refused("plot", "observations", events, "--diagnostics",
                                               files["diagnostics.json"], "--trace", files["output-traces.json"]),
        "context_from_another_fit": refused_other_fit(mantra, scratch, model, events, fx, files),
    }

    # -------------------------------------------------- the default is unchanged
    golden = "validation/plotting/fixtures/golden_bundle"
    golden_subject = json.loads((root / golden / "diagnostics.json").read_text())["subjects"][0]["subject"]
    default = scratch / "default.figure.json"
    mantra.run("plot", "observations", golden, "--diagnostics", golden, "--subject", golden_subject, "--output", default)
    report["default_unchanged"] = default.read_bytes() == (root / "validation/plotting/figures/observations.figure.json").read_bytes()

    # -------------------------------------------------- a project plotset draws the same figure
    report["plotset"] = plotset_check(mantra, scratch, bundle, bundle_figure, subjects)

    # -------------------------------------------------- renderings
    for name in figures:
        spec = (study / "figures" / f"{name}.figure.json").relative_to(root)
        size = ["--width", "960", "--height", "640"]
        mantra.run("plot", "render", spec, "--format", "png", "--output", (study / "assets" / f"{name}.png").relative_to(root), *size)
    report["figures"] = sorted(figures)

    evidence_provenance.stamp(report, root)
    (study / "reports" / "observation_profiles.json").write_bytes(dump(report))
    print(f"observation profiles: {len(figures)} figures, {len(report['refusals'])} refusals")


def refused_other_fit(mantra, scratch, model, events, fx, files):
    """A typical trace of a second fit (one iteration fewer) beside the first fit's individual trace."""
    other = scratch / "other_fit"
    mantra.run("fit", model, events, "--max-iterations", "3", "--no-uncertainty", "--threads", "1",
               "--output-trace-request", fx["sparse_typical.request.json"], "--bundle", other)
    return mantra.refused("plot", "observations", events, "--curve-source", "trace", "--trace", files["output-traces.json"],
                          "--trace", other / "output-traces.json", "--subject", "simple-01")


def plotset_check(mantra, scratch, bundle, bundle_figure, subjects):
    """The profile as a plot of a recorded plotset over the fit's run: the figure it records draws
    the layers and tables the command draws."""
    project = scratch / "project"
    mantra.run("project", "init", project, "--name", "profiles")
    mantra.run("project", "record-attempt", "--project", project, "--bundle", bundle, "--name", "fit")
    fit = {"source": "fit"}
    arguments = [fit, "--diagnostics", fit, "--curve-source", "trace", "--trace", fit, "--record-predictions",
                 "--mark-sampled-maximum"]
    for s in subjects:
        arguments += ["--subject", s]
    plotset = scratch / "plotset.json"
    plotset.write_bytes(dump({
        "schema_version": "mantra.plotset/v1alpha1", "name": "profiles",
        "sources": {"fit": {"kind": "ref", "name": "fit"}}, "formats": ["svg"],
        "plots": [{"name": "profile", "builder": "observations", "arguments": arguments}],
    }))
    checked = json.loads(mantra.run("project", "validate-plotset", "--project", project, plotset))
    mantra.run("project", "add-plotset", "--project", project, plotset, "--name", "profiles")
    rendered = json.loads(mantra.run("project", "render-plotset", "--project", project, "profiles"))
    figure_id = rendered["plots"][0]["figure_id"]
    manifest = json.loads(mantra.run("project", "show", "--project", project, figure_id))["manifest"]
    hex_ = manifest["spec"]["hex"]
    spec = json.loads((project / "objects/sha256" / hex_[:2] / hex_).read_text())
    return {"valid": checked["valid"], "outcome": rendered["plots"][0]["outcome"],
            "same_drawing": same_drawing(spec, bundle_figure)}


if __name__ == "__main__":
    main()
