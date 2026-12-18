#!/usr/bin/env python3
"""The plotset and figure evidence of issue #87, slice 4 (`validation/plotsets/README.md`).

Builds a project from the committed fit bundle and two simulations of its fitted model (one at
1 thread, one at 4), records a theme and the committed plotset, and renders it. Then it holds the
figures to what `docs/plotting.md` section 6 states: a second rendering changes nothing; the plot
drawn from the 4-thread simulation shows exactly what the 1-thread one does; a figure moves forward
through draft, reviewed and final only, each move a new figure with its own watermark and status;
the footer's defaults and overrides; a detached copy traced back by its bytes or its embedded id,
and an altered copy named; tampering with an export, a specification, a manifest or a theme found
by name; the project moved and archived with every figure still verifying; garbage collection
keeping what figures read; and every export drawn again to its own bytes.

Writes `validation/plotsets/reports/plotsets.json`, masked samples of every new document under
`validation/plotsets/reports/samples/` (ids, times and sizes masked, so a rerun writes the same
bytes) and the exports shown on the page under `validation/plotsets/assets/`, and fails on any
claim the README makes that the run does not hold.

    python3 validation/scripts/plotsets_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

FIT = "validation/plotting/fixtures/golden_bundle"
PLOTSET = "validation/plotsets/fixtures/plotset.json"
REQUEST = "validation/vpc/fixtures/requests/vpc.json"
COMPACT = "validation/plotting/fixtures/themes/compact.json"
REPLICATES = "100"
SEED = "87"


class Mantra:
    def __init__(self, binary, scratch):
        self.binary = binary
        self.scratch = str(scratch)

    def run(self, *args, ok=True):
        completed = subprocess.run([self.binary, *map(str, args)], capture_output=True, text=True)
        if ok and completed.returncode != 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} failed: {completed.stderr.strip()}")
        return completed

    def json(self, *args, ok=True):
        completed = self.run(*args, ok=ok)
        return json.loads(completed.stdout) if completed.stdout.strip() else None

    def refused(self, *args):
        completed = self.run(*args, ok=False)
        if completed.returncode == 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} was not refused")
        text = (completed.stderr.strip().splitlines() or [""])[-1]
        return mask(text.removeprefix("Error: "), self.scratch)


MASKS = [
    (re.compile(r"\b(fig|pls|thm|rev|an|data|view|cmp|dec|cor):[0-9a-f]{64}\b"), lambda m: f"{m.group(1)}:" + "0" * 64),
    (re.compile(r"\bsha256:[0-9a-f]{64}\b"), lambda m: "sha256:" + "0" * 64),
    (re.compile(r'"hex": "[0-9a-f]{64}"'), lambda m: '"hex": "' + "0" * 64 + '"'),
    (re.compile(r"\bfig:[0-9a-f]{12}\b"), lambda m: "fig:" + "0" * 12),
    (re.compile(r"\bimport-\d{8}-\d{6}-[0-9a-f]{4}\b"), lambda m: "import-00000000-000000-0000"),
    (re.compile(r"\brun-\d{14}-[0-9a-f]{4}\b"), lambda m: "run-00000000000000-0000"),
    (re.compile(r"\bproj-\d{8}-\d{6}-[0-9a-f]{4}\b"), lambda m: "proj-00000000-000000-0000"),
    (re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z"), lambda m: "1970-01-01T00:00:00Z"),
    (re.compile(r'"size_bytes": \d+'), lambda m: '"size_bytes": 0'),
    (re.compile(r'"user": "[^"]*"'), lambda m: '"user": "user"'),
]


def mask(text, scratch):
    text = text.replace(scratch, "<scratch>")
    for pattern, replace in MASKS:
        text = pattern.sub(replace, text)
    return text


def sample(layer, name, value, scratch):
    path = layer / "reports" / "samples" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((mask(json.dumps(value, indent=2), scratch) + "\n").encode())


def object_bytes(project, digest):
    hexd = digest["hex"]
    return (Path(project) / "objects" / "sha256" / hexd[:2] / hexd).read_bytes()


def writable(path):
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)


def build_project(m, project, scratch):
    """A project holding the committed fit and two simulations of its fitted model, at 1 and at 4
    threads, with refs to each and to the fit's analysis, and the house theme."""
    m.json("project", "init", project, "--name", "plotsets")
    fit = m.json("project", "record-attempt", "--project", project, "--bundle", FIT, "--name", "fit")
    m.json("project", "set-ref", "--project", project, "fit-analysis", fit["analysis_id"])
    simulations = {}
    for threads, ref in [("1", "sim"), ("4", "sim-threads4")]:
        bundle = Path(scratch) / f"simulation-{threads}"
        m.run("simulate", f"{FIT}/model/package.json", f"{FIT}/events.json", "--fit", FIT,
              "--replicates", REPLICATES, "--seed", SEED, "--threads", threads, "--bundle", bundle)
        m.json("project", "record-attempt", "--project", project, "--bundle", bundle, "--name", ref)
        report = json.loads((bundle / "simulation.json").read_text())
        recorded_threads = report["provenance"].pop("threads")
        simulations[threads] = (report, recorded_threads)
    theme = m.json("project", "add-theme", "--project", project, "--base", "light", "--patch", COMPACT,
                   "--name", "house")
    return fit, theme, simulations


def figure_of(m, project, figure_id):
    return m.json("project", "show", "--project", project, figure_id)["manifest"]


def export_text(m, project, figure_id, fmt, scratch, name):
    path = Path(scratch) / "detached" / f"{name}.{fmt}"
    path.parent.mkdir(parents=True, exist_ok=True)
    m.json("project", "export-figure", "--project", project, figure_id, "--format", fmt, "--output", path)
    return path


def without(value, *keys):
    return {k: v for k, v in value.items() if k not in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    layer = root / "validation" / "plotsets"
    for sub in ["reports", "assets"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    failures = []
    plotset_document = json.loads((root / PLOTSET).read_text())
    if plotset_document["documents"]["vpc_request"] != json.loads((root / REQUEST).read_text()):
        failures.append(f"the plotset's VPC request is not {REQUEST}")

    with tempfile.TemporaryDirectory() as scratch:
        m = Mantra(args.binary, scratch)
        project = Path(scratch) / "project"
        fit, theme, simulations = build_project(m, project, scratch)
        sample(layer, "theme_record", theme, scratch)

        # The plotset, checked and recorded; its theme named by ref is pinned to the record.
        checked = m.json("project", "validate-plotset", "--project", project, PLOTSET)
        sample(layer, "plotset_check", checked, scratch)
        recorded = m.json("project", "add-plotset", "--project", project, PLOTSET, "--name", "report")
        sample(layer, "plotset", recorded, scratch)
        pinned_theme = recorded["theme"]["base"] == theme["theme_id"]

        # First rendering, and a second with nothing changed.
        first = m.json("project", "render-plotset", "--project", project, "report")
        sample(layer, "plotset_render", first, scratch)
        second = m.json("project", "render-plotset", "--project", project, "report")
        by_plot = {p["plot"]: p for p in first["plots"]}
        figures = {name: figure_of(m, project, p["figure_id"]) for name, p in by_plot.items()
                   if p["outcome"] == "written"}
        rendering = {
            "plots": len(first["plots"]),
            "written": first["written"],
            "failed": first["failed"],
            "unchanged_on_second_rendering": second["unchanged"],
            "written_on_second_rendering": second["written"],
            "theme_pinned_to_record": pinned_theme,
            "rows": [],
        }
        for name, figure in figures.items():
            rules = sorted({s["rule"]["kind"] for s in figure["sources"]})
            rendering["rows"].append({
                "plot": name,
                "builder": figure["builder"],
                "source_rules": rules,
                "sources": len(figure["sources"]),
                "check": figure.get("check", {}).get("command"),
                "documents": sorted(figure.get("documents", {})),
                "formats": [e["format"] for e in figure["exports"]],
                "size": f"{figure['render']['width']:g} x {figure['render']['height']:g} at {figure['render']['dpi']:g} dpi",
                "theme_patches": len(figure["theme"]["patch_digests"]),
                "base_theme_is_record": figure["theme"]["base"].startswith("thm:"),
            })
        # The latest attempt of the analysis is the fit's, as recorded.
        cwres_sources = figures["cwres"]["sources"]
        latest_resolved = cwres_sources[0]["attempt_id"] == fit["attempt_id"]

        # Threads: the simulations, the checks' summaries and the drawn figures agree.
        def summary(name):
            return json.loads(object_bytes(project, figures[name]["check"]["summary"]))

        def spec(name):
            return json.loads(object_bytes(project, figures[name]["spec"]))

        one, four = summary("vpc"), summary("vpc-threads4")
        threads = {
            # A simulation report records the threads it was given, a setting, never a result.
            "simulation_threads_recorded": [simulations["1"][1], simulations["4"][1]],
            "simulation_reports_identical_but_their_threads": simulations["1"][0] == simulations["4"][0],
            "summaries_identical_but_their_sources": without(one, "sources") == without(four, "sources"),
            "summaries_differ_only_in_sources": one["sources"] != four["sources"],
            "figures_identical_but_their_provenance": without(spec("vpc"), "provenance")
            == without(spec("vpc-threads4"), "provenance"),
        }

        # Footer and watermark: defaults and overrides, read from the exports.
        obs_svg = export_text(m, project, figures["observations"]["figure_id"], "svg", scratch, "observations").read_text()
        trace_svg = export_text(m, project, figures["trace"]["figure_id"], "svg", scratch, "trace").read_text()
        short = figures["observations"]["figure_id"][: len("fig:") + 12]
        patch = Path(scratch) / "preliminary.json"
        patch.write_bytes((json.dumps({"watermark": {"lifecycle": {"draft": "PRELIMINARY"}}})).encode())
        overridden = m.json("project", "render-plotset", "--project", project, "report",
                            "--plot", "observations", "--theme-patch", patch)
        override = overridden["plots"][0]
        override_svg = export_text(m, project, override["figure_id"], "svg", scratch, "override").read_text()
        footer = [
            ["The footer prints the lifecycle state", "· draft ·" in obs_svg],
            ["The footer prints the short figure id", f"figure {short}" in obs_svg],
            ["The metadata names the whole figure id",
             f"\"figure_id\":\"{figures['observations']['figure_id']}\"" in obs_svg],
            ["A draft carries the DRAFT watermark", "watermark: DRAFT" in obs_svg],
            ["A display alias replaces a run id on the caption", "run base fit" in obs_svg],
            ["The metadata keeps the exact run id", "\"run_id\":\"run-20261101170310\"" in obs_svg],
            ["A hidden footer is not drawn", 'id="footer"' not in trace_svg],
            ["A hidden footer keeps the provenance metadata", 'id="mantra-provenance"' in trace_svg],
            ["A rendering patch replaces the draft mark", "watermark: PRELIMINARY" in override_svg],
            ["That rendering is a new figure superseding the last",
             override["outcome"] == "written" and override["supersedes"] == figures["observations"]["figure_id"]],
        ]

        # Lifecycle: forward only, each move a figure superseding the last.
        vpc_id = figures["vpc"]["figure_id"]
        vpc_short = vpc_id[: len("fig:") + 12]
        reviewed = m.json("project", "figure-status", "--project", project, vpc_short, "--to", "reviewed",
                          "--note", "intervals read against the observed percentiles")
        lifecycle = [{"move": "draft to reviewed", "outcome": "recorded",
                      "supersedes_the_last": reviewed["supersedes"] == vpc_id}]
        lifecycle.append({"move": "the superseded draft to final", "outcome": "refused",
                          "message": m.refused("project", "figure-status", "--project", project, vpc_short, "--to", "final")})
        final = m.json("project", "figure-status", "--project", project, reviewed["figure_id"], "--to", "final",
                       "--name", "vpc-final")
        lifecycle.append({"move": "reviewed to final", "outcome": "recorded",
                          "supersedes_the_last": final["supersedes"] == reviewed["figure_id"]})
        lifecycle.append({"move": "final to reviewed", "outcome": "refused",
                          "message": m.refused("project", "figure-status", "--project", project, "vpc-final",
                                               "--to", "reviewed")})
        marks = {}
        for state, figure_id in [("draft", vpc_id), ("reviewed", reviewed["figure_id"]), ("final", final["figure_id"])]:
            svg = export_text(m, project, figure_id, "svg", scratch, f"vpc-{state}").read_text()
            found = re.search(r"watermark: ([A-Z]+)", svg)
            marks[state] = {"watermark": found.group(1) if found else None, "footer_status": f"· {state} ·" in svg}
            png = export_text(m, project, figure_id, "png", scratch, f"vpc-{state}")
            shutil.copyfile(png, layer / "assets" / f"vpc-{state}.png")
        shutil.copyfile(export_text(m, project, figures["observations"]["figure_id"], "png", scratch, "obs"),
                        layer / "assets" / "observations-draft.png")
        listing = m.json("project", "figures", "--project", project)
        sample(layer, "figure_list", listing, scratch)
        sample(layer, "figure", final, scratch)

        # Resolution from a detached copy, a printed short id and a prefix.
        detached_png = export_text(m, project, "vpc-final", "png", scratch, "detached")
        detached_svg = export_text(m, project, "vpc-final", "svg", scratch, "detached")
        by_bytes = m.json("project", "resolve-figure", "--project", project, "--file", detached_png)
        sample(layer, "figure_resolution", by_bytes, scratch)
        printed = re.search(r"figure (fig:[0-9a-f]{12})", detached_svg.read_text()).group(1)
        by_short = m.json("project", "resolve-figure", "--project", project, printed)
        by_prefix = m.json("project", "resolve-figure", "--project", project, final["figure_id"][4:10])
        altered = Path(scratch) / "detached" / "altered.svg"
        altered.write_bytes((detached_svg.read_text().replace("· final ·", "· final, approved ·")).encode())
        by_embedded = m.json("project", "resolve-figure", "--project", project, "--file", altered)
        altered_verify = m.json("project", "verify-figure", "--project", project, "vpc-final", "--file", altered, ok=False)
        resolution = [
            ["The final PNG, by its bytes", by_bytes["by"], by_bytes["figure_id"] == final["figure_id"]],
            ["The short id its footer prints", by_short["by"], by_short["figure_id"] == final["figure_id"]],
            ["A six-character prefix", by_prefix["by"], by_prefix["figure_id"] == final["figure_id"]],
            ["An altered SVG, by the id it carries", by_embedded["by"],
             by_embedded["figure_id"] == final["figure_id"] and by_embedded["file_matches"] is False],
            ["The altered SVG held to the figure", "verify-figure --file", not altered_verify["valid"]],
        ]
        too_short = m.refused("project", "resolve-figure", "--project", project, "abc")

        # Reproduction: every figure drawn again to its own bytes.
        verified = m.json("project", "verify-figure", "--project", project)
        # The sample is one named figure's: the listing's order follows the ids.
        sample(layer, "figure_verification",
               m.json("project", "verify-figure", "--project", project, "vpc-final"), scratch)
        redrawn = [c for f in verified["figures"] for c in f["checks"] if c["check"].endswith("drawn again to the same bytes")]
        reproduction = {
            "figures": len(verified["figures"]),
            "exports_drawn_again": len(redrawn),
            "identical": sum(1 for c in redrawn if c["passed"]),
            "all_checks_pass": verified["valid"],
        }

        # Garbage collection keeps what figures read and name.
        gc = m.json("project", "gc", "--project", project)
        figure_objects = {d["hex"] for f in (figure_of(m, project, row["figure_id"]) for row in
                          m.json("project", "figures", "--project", project, "--all")["figures"])
                          for d in [f["spec"], f["theme"]["object"], *[e["digest"] for e in f["exports"]],
                                    *([f["check"]["summary"]] if f.get("check") else []), *f.get("documents", {}).values()]}
        orphaned = {Path(o["path"]).name for o in gc["orphans"]}
        collection = {
            "runs_reached_by_figures": sum(1 for r in gc["retained_runs"] if any(b.startswith("figure ") for b in r["because"])),
            "runs_reached_by_plotsets": sum(1 for r in gc["retained_runs"] if any(b.startswith("plotset ") for b in r["because"])),
            "unreached_runs": len(gc["unreached_runs"]),
            "figure_objects": len(figure_objects),
            "figure_objects_orphaned": len(figure_objects & orphaned),
        }

        # Tampering, each on its own copy of the project.
        def tampered(label, change):
            copy = Path(scratch) / f"tamper-{label}"
            shutil.copytree(project, copy)
            change(copy)
            report = m.json("project", "verify-figure", "--project", copy, "vpc-final", ok=False)
            store = m.json("project", "verify", "--project", copy, ok=False)
            failed = [c["check"] for f in report["figures"] for c in f["checks"] if not c["passed"]]
            return {"tamper": label, "figure_valid": report["valid"], "failed_checks": failed,
                    "project_valid": store["valid"]}

        def edit_object(digest, edit):
            def change(copy):
                path = copy / "objects" / "sha256" / digest["hex"][:2] / digest["hex"]
                writable(path)
                path.write_bytes(edit(path.read_bytes()))
            return change

        svg_export = next(e for e in final["exports"] if e["format"] == "svg")

        def edit_manifest(copy):
            path = copy / "manifests" / "figures" / (final["figure_id"].replace(":", "-") + ".json")
            manifest = json.loads(path.read_text())
            manifest["note"] = "approved by the steering committee"
            writable(path)
            path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode())

        def remove_theme(copy):
            path = copy / "objects" / "sha256" / final["theme"]["object"]["hex"][:2] / final["theme"]["object"]["hex"]
            writable(path.parent)
            path.unlink()

        tampering = [
            tampered("an SVG export's text edited",
                     edit_object(svg_export["digest"], lambda b: b.replace(b"\xc2\xb7 final \xc2\xb7", b"\xc2\xb7 approved \xc2\xb7"))),
            tampered("the specification's title edited",
                     edit_object(final["spec"], lambda b: b.replace(b'"title": "', b'"title": "Approved ', 1))),
            tampered("the manifest's note edited", edit_manifest),
            tampered("the resolved theme removed", remove_theme),
        ]

        # Moving the project and archiving it: every figure still verifies.
        moved = Path(scratch) / "moved" / "elsewhere"
        moved.parent.mkdir()
        shutil.move(str(project), moved)
        after_move = m.json("project", "verify-figure", "--project", moved)
        archive = Path(scratch) / "archive"
        m.json("project", "export", "--project", moved, "--archive", archive)
        imported = Path(scratch) / "imported"
        m.json("project", "import", "--archive", archive, "--into", imported)
        after_import = m.json("project", "verify-figure", "--project", imported)
        relocation = [
            ["Moved to another directory", len(after_move["figures"]), after_move["valid"]],
            ["Exported and imported as an archive", len(after_import["figures"]), after_import["valid"]],
        ]

        # The starter plotset of the fit, with its VPC, drawn whole.
        starter_path = Path(scratch) / "starter.json"
        m.run("project", "starter-plotset", "--project", moved, "--fit", "fit", "--simulation", "sim",
              "--vpc-request", REQUEST, "--output", starter_path)
        starter = json.loads(starter_path.read_text())
        m.json("project", "add-plotset", "--project", moved, starter_path, "--name", "starter")
        starter_render = m.json("project", "render-plotset", "--project", moved, "starter")
        starter_summary = {
            "plots": [p["name"] for p in starter["plots"]],
            "written": starter_render["written"],
            "unchanged": starter_render["unchanged"],
            "failed": starter_render["failed"],
        }

        # Refusals by name.
        bad = Path(scratch) / "bad.json"

        def refusal(label, change):
            document = json.loads((root / PLOTSET).read_text())
            change(document)
            bad.write_bytes((json.dumps(document)).encode())
            report = m.json("project", "validate-plotset", "--project", moved, bad, ok=False)
            return {"case": label, "refused": not report["valid"],
                    "problems": [mask(p, scratch) for p in report["problems"]]}

        refusals = [
            refusal("a plot naming `render`", lambda d: d["plots"][0].update(builder="render")),
            refusal("an argument the builder does not take", lambda d: d["plots"][0]["arguments"].append("--colour")),
            refusal("`--output` among the arguments", lambda d: d["plots"][0]["arguments"].extend(["--output", "x.json"])),
            refusal("an input naming no declared source", lambda d: d["plots"][0]["arguments"].append({"source": "elsewhere"})),
            refusal("a summary read without a check", lambda d: d["plots"][0]["arguments"].append({"summary": True})),
            refusal("a pinned run not in the project", lambda d: d["sources"].update(fit={"kind": "run", "run": "run-not-here"})),
            refusal("a theme that is neither built in nor recorded", lambda d: d["theme"].update(base="sepia")),
            refusal("a destination outside the project", lambda d: d.update(destination="../exports")),
        ]
        refusals.append({"case": "a figure id prefix of three characters", "refused": True, "problems": [too_short]})

    report = {
        "schema": "mantra.plotsets-evidence/v1alpha1",
        "fit": FIT,
        "plotset": PLOTSET,
        "replicates": int(REPLICATES),
        "seed": int(SEED),
        "rendering": rendering,
        "latest_rule_resolved_to_the_fit": latest_resolved,
        "threads": threads,
        "footer": [{"check": c, "holds": h} for c, h in footer],
        "lifecycle": lifecycle,
        "marks": marks,
        "resolution": [{"case": c, "by": b, "resolved": r} for c, b, r in resolution],
        "reproduction": reproduction,
        "collection": collection,
        "tampering": tampering,
        "relocation": [{"case": c, "figures": n, "valid": v} for c, n, v in relocation],
        "starter": starter_summary,
        "refusals": refusals,
    }
    evidence_provenance.stamp(report, root)

    # What the README states.
    if rendering["written"] != rendering["plots"] or rendering["failed"]:
        failures.append(f"the first rendering wrote {rendering['written']} of {rendering['plots']}")
    if rendering["unchanged_on_second_rendering"] != rendering["plots"] or rendering["written_on_second_rendering"]:
        failures.append("a second rendering with nothing changed recorded a figure")
    if not pinned_theme:
        failures.append("the plotset's theme ref was not pinned to the theme record")
    if not latest_resolved:
        failures.append("the latest rule did not resolve to the fit's attempt")
    for key, value in threads.items():
        if value is False:
            failures.append(f"threads: {key} does not hold")
    for check, holds in footer:
        if not holds:
            failures.append(f"footer: {check} does not hold")
    expected_marks = {"draft": "DRAFT", "reviewed": "REVIEWED", "final": None}
    for state, mark in marks.items():
        if mark["watermark"] != expected_marks[state] or not mark["footer_status"]:
            failures.append(f"the {state} figure carries {mark}")
    for row in lifecycle:
        if row["outcome"] == "recorded" and not row["supersedes_the_last"]:
            failures.append(f"{row['move']} does not supersede the figure it moved")
    for case, _, resolved in resolution:
        if not resolved:
            failures.append(f"resolution: {case} failed")
    if reproduction["identical"] != reproduction["exports_drawn_again"] or not reproduction["all_checks_pass"]:
        failures.append("an export was not drawn again to its own bytes")
    if collection["figure_objects_orphaned"] or collection["unreached_runs"] or not collection["runs_reached_by_figures"]:
        failures.append(f"garbage collection: {collection}")
    for row in tampering:
        if row["figure_valid"] or row["project_valid"] or not row["failed_checks"]:
            failures.append(f"tampering went unnoticed: {row}")
    for case, _, valid in relocation:
        if not valid:
            failures.append(f"{case}: a figure no longer verifies")
    if starter_summary["failed"] or starter_summary["written"] + starter_summary["unchanged"] != len(starter_summary["plots"]):
        failures.append(f"the starter plotset: {starter_summary}")
    for row in refusals:
        if not row["refused"] or not row["problems"]:
            failures.append(f"not refused: {row['case']}")

    path = layer / "reports" / "plotsets.json"
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path.relative_to(root)}")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
