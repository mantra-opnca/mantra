#!/usr/bin/env python3
"""Issue #238 (research): the model-discrimination study, run as the preregistered
`validation/model_discrimination/protocol.json`.

    python3 validation/scripts/model_discrimination_study.py [ROOT] --mode smoke|full [--part NAME]

Every number comes from the `mantra discriminate` commands on the committed fixtures; this script
writes the requests (from the builders of `model_discrimination_fixtures.py`), runs them, and
assembles one report. Parts:

- **simple**: two simple hypotheses beside the closed form (level, power).
- **nested**, **boundary**: empirical critical values by size, and the chi-square rule re-judged
  on the same fits (a checkpoint holds fits, never decisions).
- **error**, **overlap**: non-nested and overlapping pairs; AIC and BIC re-judged on the fits.
- **endpoint**: the joint score, declared weightings on the same fits, each endpoint left out.
- **site**: a site-level pair, and the mapped analysis's refusal of its unit.
- **accelerators**: mapped, estimated-noncentrality and local-noncentrality power beside the
  study's at the same (nominal or fixed) threshold, with their cost in fits and iterations.
- **geometry**: diagnostics and baselines ranked against the study's power across the designs.

A full run keeps its checkpoints under `target/model_discrimination/full/` and resumes from them.
The smoke tier runs every part at a handful of replicates; its rates mean nothing but that the
machinery ran, and it writes smoke-marked files only.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import model_discrimination_fixtures as fixtures  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from sindy_effect_common import read_json, run, write_json  # noqa: E402

SCHEMA = "mantra.validation.model-discrimination-study/v1alpha1"
NORMAL = 1.959963984540054
CHI_SQUARE = {"provider": "nominal", "reference": "chi_square", "level": 0.05, "regular": True}
# The boundary pair frees a variance and its covariance (two coordinates). The protocol named the
# one-coordinate values (3.841, and 2.706 of the 50:50 mixture of chi-square 0 and 1); the pair's
# own are chi-square(2) and the 50:50 mixture of chi-square 1 and 2. All four are judged.
BOUNDARY_VALUES = {"chi_square_1": 3.841458820694124, "mixture_0_1": 2.705543454095404,
                   "chi_square_2": 5.991464547107979, "mixture_1_2": 5.138380785321452}
PARTS = ("simple", "nested", "boundary", "error", "overlap", "endpoint", "site", "accelerators",
         "geometry", "invariance")
ENDPOINT_WEIGHTS = {"parent_only": (1.0, 0.0), "parent_3_to_1": (0.75, 0.25), "equal": (0.5, 0.5),
                    "metabolite_3_to_1": (0.25, 0.75), "metabolite_only": (0.0, 1.0)}


def settings(mode, protocol):
    if mode == "smoke":
        return {"calibration": 12, "evaluation": 8, "simple": 400, "sizes": [12, 24],
                "audit": [(12, "rich"), (12, "sparse"), (24, "rich"), (24, "early")],
                "effects": [0.5, 0.75], "endpoint": 3, "invariance": 8,
                "left_out": {"replicates": 2, "max_iterations": 30},
                "mapped": {"units": 96, "resamples": 200, "pools": 2},
                "parametric": {"replicates": 12, "bootstrap": 20}}
    replicates, designs = protocol["replicates"], protocol["designs"]
    return {"calibration": replicates["calibration"], "evaluation": replicates["evaluation"],
            "simple": protocol["fixtures"]["simple"]["replicates"]["evaluation"],
            "sizes": designs["sizes"],
            "audit": [(n, s) for n in designs["sizes"] for s in designs["schedules"]],
            "effects": protocol["fixtures"]["nested"]["effects"], "endpoint": replicates["evaluation"],
            "invariance": 50,
            # A deviation from the protocol's replicate count, stated on the page: with one
            # endpoint removed a fit of the model that endpoint informed walks a boundary for its
            # whole budget, about half a minute a replicate.
            "left_out": {"replicates": 50, "max_iterations": 200},
            "mapped": {"units": 1000, "resamples": 10000, "pools": 5},
            "parametric": {"replicates": 100, "bootstrap": 1000}}


class Study:
    def __init__(self, root, mode, protocol, fresh):
        self.root, self.mode, self.protocol = root, mode, protocol
        self.set = settings(mode, protocol)
        self.fixtures = root / "validation" / "model_discrimination" / "fixtures"
        self.work = root / "target" / "model_discrimination" / mode
        if fresh:
            # A smoke run starts from nothing; a full run resumes from its checkpoints.
            shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True, exist_ok=True)
        # A request names its external models and design events beside itself.
        for path in self.fixtures.glob("*.json"):
            shutil.copyfile(path, self.work / path.name)
        self.schedules = protocol["designs"]["schedules"]
        for size, schedule in {(n, "rich") for n in self.set["sizes"]} | set(self.set["audit"]):
            weights = [fixtures.WEIGHTS[i % len(fixtures.WEIGHTS)] for i in range(size)]
            write_json(self.work / f"{self.design(size, schedule)}.events.json",
                       fixtures.template(weights=weights, times=self.schedules[schedule]))
        self.seconds = {}

    @staticmethod
    def design(size, schedule):
        return f"n{size}_{schedule}"

    def designs(self, pairs):
        return [{"kind": "events", "id": self.design(n, s), "events": f"{self.design(n, s)}.events.json"}
                for n, s in pairs]

    def rich(self):
        return self.designs([(n, "rich") for n in self.set["sizes"]])

    def replicates(self, calibration=True, evaluation=None):
        value = {"evaluation": evaluation or self.set["evaluation"]}
        if calibration:
            value["calibration"] = self.set["calibration"]
        return value

    def command(self, leaf, pair, events, name, request, checkpoint=None, extra=()):
        """Runs one `mantra discriminate` leaf; the report, or the refusal's text."""
        request_path = self.work / f"{name}.request.json"
        write_json(request_path, request)
        output = self.work / f"{name}.{leaf}.json"
        argv = ["discriminate", leaf, *(self.work / f"{model}.model.json" for model in pair),
                self.work / events, request_path, "--output", output, *extra]
        if checkpoint:
            argv += ["--checkpoint", self.work / f"{checkpoint}.ndjson"]
        output.unlink(missing_ok=True)
        result, seconds = run(argv)
        self.seconds[f"{name}.{leaf}"] = round(seconds, 1)
        if result.returncode != 0:
            return {"refused": result.stderr.strip().splitlines()[-1][:600]}
        return read_json(output)


def rate(value):
    if value is None:
        return None
    interval = value.get("interval") or {}
    return {"count": value["count"], "of": value["of"], "rate": value.get("rate"),
            "lower": interval.get("lower"), "upper": interval.get("upper")}


def cell_summary(cell):
    out = {"scenario": cell["scenario"], "point": cell["point"], "generator": cell["generator"],
           "counts": cell["counts"],
           "rates": {name: rate(cell["rates"][name]) for name in ("prefer_a", "prefer_b", "indeterminate", "failed")},
           "failures": cell.get("failures", {}),
           "indeterminate_reasons": cell.get("indeterminate_reasons", {}),
           "iterations": cell["fits_a"]["iterations"] + cell["fits_b"]["iterations"],
           "boundary": [cell["fits_a"]["at_boundary"], cell["fits_b"]["at_boundary"]]}
    if cell.get("hypothesis"):
        out["hypothesis"] = {"name": cell["hypothesis"]["name"], **rate(cell["hypothesis"]["rate"])}
    if cell.get("statistic"):
        out["statistic"] = {key: cell["statistic"][key] for key in ("valid", "mean", "sd", "quantiles")}
    if cell.get("endpoints"):
        out["endpoints"] = {e["endpoint"]: {"mean_delta": e["mean_delta"], "favours_a": e["favours_a"],
                                            "favours_b": e["favours_b"], "of": e["of"]}
                            for e in cell["endpoints"]}
        out["endpoint_conflicts"] = rate(cell.get("endpoint_conflicts"))
    if cell.get("gates"):
        out["gates"] = cell["gates"]
    return out


def summary(report):
    """What the pages read of a study report; a refusal is kept as it is."""
    if "refused" in report:
        return report
    return {"request_digest": report["provenance"]["request_digest"], "notes": report.get("notes", []),
            "designs": [{"design": d["design"], "subjects": d["subjects"],
                         "informative_records": d["informative_records"], "thresholds": d["thresholds"],
                         "cells": [cell_summary(c) for c in d["cells"]]} for d in report["designs"]]}


def with_decision(request, **changes):
    return {**request, "decision": {**request["decision"], **changes}}


# ----------------------------------------------------------------------------------------------
# Parts


def part_simple(study):
    request = fixtures.simple_request({"evaluation": study.set["simple"]})
    report = study.command("study", ("linear_a", "linear_b"), "linear.events.json", "simple", request, "simple")
    return {"closed_form": {**fixtures.neyman_pearson(), "level": fixtures.LINEAR["level"]},
            "study": summary(report)}


def nested_request(study, designs=None, effects=None):
    request = fixtures.nested_request(study.replicates(), [], effects or study.set["effects"])
    request["designs"] = designs or study.rich()
    return request


def part_nested(study):
    pair, events = ("nested_restricted", "nested_full"), "pk_weight.events.json"
    request = nested_request(study)
    empirical = study.command("study", pair, events, "nested", request, "nested")
    nominal = {**with_decision(request, reject_a_above=CHI_SQUARE), "gates": {}}
    chi_square = study.command("study", pair, events, "nested_chi_square", nominal, "nested")
    return {"empirical": summary(empirical), "chi_square": summary(chi_square)}


def boundary_request(study):
    request = fixtures.boundary_request(study.replicates())
    request["designs"] = study.rich()
    return request


def part_boundary(study):
    pair, events = ("boundary_restricted", "nested_restricted"), "pk_weight.events.json"
    request = boundary_request(study)
    empirical = study.command("study", pair, events, "boundary", request, "boundary")
    out = {"empirical": summary(empirical)}
    for name, value in BOUNDARY_VALUES.items():
        fixed = with_decision(request, reject_a_above={"provider": "fixed", "value": value})
        out[name] = summary(study.command("study", pair, events, f"boundary_{name}", fixed, "boundary"))
    return out


def error_requests(study, designs=None):
    base = fixtures.error_request(study.replicates(calibration=False), designs=designs or study.rich())
    zero = fixtures.TWO_SIDED(0.0, 0.0)
    return {"vuong": base,
            "aic": {**base, "statistic": {"kind": "aic_difference"}, "decision": zero},
            "bic": {**base, "statistic": {"kind": "bic_difference", "sample_size": "informative_records"},
                    "decision": zero}}


def part_error(study):
    pair, events = ("nested_restricted", "error_additive"), "pk_weight.events.json"
    return {name: summary(study.command("study", pair, events, f"error_{name}", request, "error"))
            for name, request in error_requests(study).items()}


def part_overlap(study):
    request = fixtures.overlap_request(study.replicates(), designs=study.rich())
    report = study.command("study", ("nested_full", "weight_volume"), "pk_weight.events.json",
                           "overlap", request, "overlap")
    return {"study": summary(report)}


def part_endpoint(study):
    pair, events = ("endpoint_a", "endpoint_b"), "endpoint.events.json"
    replicates = {"evaluation": study.set["endpoint"]}
    base = fixtures.endpoint_request(replicates)
    out = {"joint": summary(study.command("study", pair, events, "endpoint_joint", base, "endpoint"))}
    out["weighted"] = {}
    for name, (parent, metabolite) in ENDPOINT_WEIGHTS.items():
        statistic = {"kind": "weighted_endpoint_utility", "shared": 0.0,
                     "weights": {"PARENT": parent, "METABOLITE": metabolite}}
        request = {**base, "statistic": statistic}
        out["weighted"][name] = summary(
            study.command("study", pair, events, f"endpoint_{name}", request, "endpoint"))
    out["left_out"] = {}
    for endpoint in ("PARENT", "METABOLITE"):
        left = study.set["left_out"]
        request = {**base, "leave_out_endpoints": [endpoint], "replicates": {"evaluation": left["replicates"]}}
        request["models"] = {side: {**model, "fit": {"max_iterations": left["max_iterations"]}}
                             for side, model in base["models"].items()}
        name = f"endpoint_without_{endpoint.lower()}"
        out["left_out"][endpoint] = summary(study.command("study", pair, events, name, request, name))
    return out


def part_site(study):
    pair, events = ("site_restricted", "site_full"), "site.events.json"
    request = fixtures.site_request(study.replicates())
    report = study.command("study", pair, events, "site", request, "site")
    fixed = {**with_decision(request, reject_a_above={"provider": "fixed", "value": 2.0}),
             "mapped": study.set["mapped"]}
    mapped = study.command("mapped", pair, events, "site_mapped", fixed)
    cells = [] if "refused" in mapped else [
        {"scenario": c["scenario"], "point": c["point"], "not_assessed": c.get("not_assessed"),
         "assessed": c.get("rates") is not None} for d in mapped["designs"] for c in d["cells"]]
    return {"study": summary(report), "mapped": mapped if "refused" in mapped else {"cells": cells}}


def mapped_cells(report):
    if "refused" in report:
        return report
    out = []
    for design in report["designs"]:
        for cell in design["cells"]:
            row = {"design": design["design"], "scenario": cell["scenario"], "point": cell["point"],
                   "not_assessed": cell.get("not_assessed")}
            if cell.get("rates"):
                row["rates"] = cell["rates"]
                row["power"] = cell.get("power")
                row["large"] = {key: cell["large"][key] for key in
                                ("units", "copies", "mean_difference", "sd_difference", "iterations")}
            out.append(row)
    return {"fits": report["fits"], "cells": out}


def part_accelerators(study):
    """Each accelerator beside the study at one supplied threshold. The nested pair is judged by
    the chi-square rule (re-judged from the nested part's checkpoint), the error pair by its
    fixed normal thresholds."""
    out = {}
    pk = "pk_weight.events.json"
    nested = {**with_decision(nested_request(study), reject_a_above=CHI_SQUARE), "gates": {},
              "mapped": study.set["mapped"], "parametric": study.set["parametric"]}
    pair = ("nested_restricted", "nested_full")
    out["nested"] = {
        "mapped": mapped_cells(study.command("mapped", pair, pk, "nested_acc", nested)),
        "parametric": study.command("parametric", pair, pk, "nested_acc", nested, "nested")}
    error = {**error_requests(study)["vuong"], "mapped": study.set["mapped"],
             "parametric": study.set["parametric"]}
    pair = ("nested_restricted", "error_additive")
    out["error"] = {
        "mapped": mapped_cells(study.command("mapped", pair, pk, "error_acc", error)),
        "parametric": study.command("parametric", pair, pk, "error_acc", error, "error")}
    boundary = {**with_decision(boundary_request(study),
                                reject_a_above={"provider": "fixed", "value": BOUNDARY_VALUES["chi_square_2"]}),
                "mapped": study.set["mapped"], "parametric": study.set["parametric"]}
    pair = ("boundary_restricted", "nested_restricted")
    out["boundary"] = {
        "mapped": mapped_cells(study.command("mapped", pair, pk, "boundary_acc", boundary)),
        "parametric": study.command("parametric", pair, pk, "boundary_acc", boundary, "boundary")}
    for name in ("nested", "error", "boundary"):
        parametric = out[name]["parametric"]
        if "refused" not in parametric:
            out[name]["parametric"] = {
                "degrees_of_freedom": parametric["degrees_of_freedom"],
                "cells": [{"design": d["design"], **c} for d in parametric["designs"] for c in d["cells"]]}
    return out


def geometry_cells(report):
    if "refused" in report:
        return report
    return {"information": report["information"],
            "cells": [{"design": d["design"], "subjects": d["subjects"],
                       "informative_records": d["informative_records"], **c}
                      for d in report["designs"] for c in d["cells"]]}


def part_geometry(study):
    """The audit's designs: the study's rate (the target), the geometry report and the mapped
    analysis's large fits (the cross-projection), on the nested pair at one effect and on the
    error pair under each of its generators."""
    designs, pk = study.designs(study.set["audit"]), "pk_weight.events.json"
    effect = 0.5
    out = {"designs": [d["id"] for d in designs], "effect": effect}
    pair = ("nested_restricted", "nested_full")
    request = {**nested_request(study, designs, [effect]), "gates": {}}
    nominal = {**with_decision(request, reject_a_above=CHI_SQUARE), "mapped": study.set["mapped"]}
    out["nested"] = {
        "study": summary(study.command("study", pair, pk, "audit_nested", request, "audit_nested")),
        "geometry": geometry_cells(study.command("geometry", pair, pk, "audit_nested", request)),
        "mapped": mapped_cells(study.command("mapped", pair, pk, "audit_nested_mapped", nominal))}
    pair = ("nested_restricted", "error_additive")
    request = error_requests(study, designs)["vuong"]
    request["scenarios"] = request["scenarios"][:2]
    out["error"] = {
        "study": summary(study.command("study", pair, pk, "audit_error", request, "audit_error")),
        "geometry": geometry_cells(study.command("geometry", pair, pk, "audit_error", request)),
        "mapped": mapped_cells(study.command(
            "mapped", pair, pk, "audit_error_mapped", {**request, "mapped": study.set["mapped"]}))}
    return out


def part_invariance(study):
    """One short nested study at 1, 2 and 8 threads, and resumed from a checkpoint cut in half."""
    pair, events = ("nested_restricted", "nested_full"), "pk_weight.events.json"
    count = study.set["invariance"]
    request = fixtures.nested_request({"calibration": count, "evaluation": count}, [12], [0.75])
    digests = {}
    for threads in (1, 2, 8):
        name = f"invariance_t{threads}"
        report = study.command("study", pair, events, name, request, extra=["--threads", threads])
        digests[f"threads_{threads}"] = digest(report)
    checkpoint = study.work / "invariance.ndjson"
    checkpoint.unlink(missing_ok=True)
    study.command("study", pair, events, "invariance_first", request, "invariance")
    lines = checkpoint.read_bytes().splitlines(keepends=True)
    checkpoint.write_bytes(b"".join(lines[: 1 + (len(lines) - 1) // 2]))
    digests["resumed"] = digest(study.command("study", pair, events, "invariance_resumed", request, "invariance"))
    return {"replicates": count, "kept_lines": 1 + (len(lines) - 1) // 2, "lines": len(lines),
            "digests": digests, "identical": len(set(digests.values())) == 1}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


RUNNERS = {"simple": part_simple, "nested": part_nested, "boundary": part_boundary, "error": part_error,
           "overlap": part_overlap, "endpoint": part_endpoint, "site": part_site,
           "accelerators": part_accelerators, "geometry": part_geometry, "invariance": part_invariance}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--part", action="append", choices=PARTS,
                        help="run these parts only, keeping the report's others (development)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation" / "model_discrimination"
    protocol_bytes = (layer / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    if args.mode == "full" and protocol.get("status") != "frozen":
        raise SystemExit("model_discrimination: the protocol is not frozen")
    study = Study(root, args.mode, protocol, fresh=args.mode == "smoke" and not args.part)
    path = report_path(layer / "reports", "study", args.mode)
    report = read_json(path) if args.part and path.exists() else {"parts": {}, "wall_seconds": {}}
    started = time.perf_counter()
    for name in args.part or PARTS:
        print(f"model_discrimination: {name}", flush=True)
        report["parts"][name] = RUNNERS[name](study)
    report["wall_seconds"].update(study.seconds)
    report["wall_seconds"]["total"] = round(time.perf_counter() - started, 1)
    report = {"schema_version": SCHEMA, "mode": args.mode,
              "protocol_digest": hashlib.sha256(protocol_bytes).hexdigest(),
              "settings": {**study.set, "audit": [list(pair) for pair in study.set["audit"]]},
              "parts": report["parts"], "wall_seconds": report["wall_seconds"]}
    evidence_provenance.stamp(report, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
