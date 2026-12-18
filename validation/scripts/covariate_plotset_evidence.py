#!/usr/bin/env python3
"""The covariate-analysis starter plotsets of issue #380 (`validation/covariate_plotset/README.md`).

One simulated population (80 subjects, weight and sex, both acting on clearance and weight on
volume) is analysed twice. A FREM model of weight and sex is constructed, fitted and reported with
its contrast draws; the base model is fitted, searched (COSSAC on `LaplaceContinuous`), the selected
structure written into the model and refitted, both fits simulated, and a PostRe full model fitted
on a draw bank of the base fit. Every run is recorded in one project, the two covariate starters
are written from them (`mantra project starter-plotset --kind covariate-frem|covariate-search`),
recorded and rendered.

The script then holds the figures to their inputs. Every plotted estimate and interval of the
effect forests is found in the report it was read from, by numbers this script computes from the
report itself; the interval-only source carries its report's qualification and no distribution;
the search figures' statuses and statistics are the report's; the matched VPC's two columns are the
two named checks' summaries, stratum by stratum; a panel the inputs cannot supply is in the
plotset's `omitted` with its reason and is never drawn; requests that do not match are refused by
name; and every export verifies through the project workflow.

Writes `validation/covariate_plotset/reports/covariate_plotset.json`, the population under
`fixtures/`, and the figures shown on the page under `assets/`.

    python3 validation/scripts/covariate_plotset_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = "validation/covariate_plotset"
FIXTURES = f"{LAYER}/fixtures"
EVENTS = f"{FIXTURES}/population.events.json"
BASE = "validation/frem/fixtures/base.model.json"
DRAWS = "300"
REPLICATES = "200"
SEED = "380"
# The selected structure's terms, as `mantra model add-covariate-term` writes them.
TERMS = {
    "CL_i~WT": ["CL_i", "WT", "--term", "linear", "--entry", "multiplicative", "--chart", "log",
                "--reference", "70", "--coefficient", "THETA_CL_WT=0:1"],
    "V_i~WT": ["V_i", "WT", "--term", "linear", "--entry", "multiplicative", "--chart", "log",
               "--reference", "70", "--coefficient", "THETA_V_WT=0:1"],
    "CL_i~SEX": ["CL_i", "SEX", "--term", "treatment_contrasts", "--entry", "multiplicative",
                 "--levels", "F,M", "--reference-level", "F", "--coefficient", "THETA_CL_SEX_M=0:1"],
    "V_i~SEX": ["V_i", "SEX", "--term", "treatment_contrasts", "--entry", "multiplicative",
                "--levels", "F,M", "--reference-level", "F", "--coefficient", "THETA_V_SEX_M=0:1"],
}
# The figures the page shows: (plotset, plot) -> asset name.
SHOWN = {
    ("covariates-frem", "effects-forest"): "frem-effects-forest.png",
    ("covariates-frem", "effects-combined"): "frem-effects-combined.png",
    ("covariates-frem", "effect-profile-WT"): "frem-effect-profile-wt.png",
    ("covariates-frem", "variability"): "frem-variability.png",
    ("covariates-frem", "joint-correlation"): "frem-joint-correlation.png",
    ("covariates-frem", "covariate-correlation"): "covariate-correlation.png",
    ("covariates-search", "search-path"): "search-path.png",
    ("covariates-search", "search-candidates"): "search-candidates.png",
    ("covariates-search", "effects-forest"): "full-model-effects-forest.png",
    ("covariates-search", "vpc-matched"): "vpc-matched.png",
}


class Mantra:
    def __init__(self, binary, scratch):
        self.binary = binary
        self.scratch = str(scratch)

    def run(self, *args, ok=True):
        completed = subprocess.run([self.binary, *map(str, args)], capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL)
        if ok and completed.returncode != 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} failed: {completed.stderr.strip()[-600:]}")
        return completed

    def json(self, *args):
        completed = self.run(*args)
        return json.loads(completed.stdout) if completed.stdout.strip() else None

    def refused(self, *args):
        completed = self.run(*args, ok=False)
        if completed.returncode == 0:
            raise SystemExit(f"mantra {' '.join(map(str, args))} was not refused")
        text = (completed.stderr.strip().splitlines() or [""])[-1]
        return text.removeprefix("Error: ").replace(self.scratch, "<scratch>")


def read(path):
    return json.loads(Path(path).read_text())


def object_bytes(project, digest):
    hexd = digest["hex"]
    return (Path(project) / "objects" / "sha256" / hexd[:2] / hexd).read_bytes()


def column(table, name):
    """A spec column's values as a list (a category column decoded)."""
    values = next(c for c in table["columns"] if c["name"] == name)["values"]
    if values["kind"] == "category":
        return [values["levels"][code] for code in values["codes"]]
    return values["data"]


def rows_of(spec, layer):
    table = next(t for t in spec["tables"] if t["id"] == layer["table"])
    names = [c["name"] for c in table["columns"]]
    return [dict(zip(names, row)) for row in zip(*(column(table, n) for n in names))]


def close(a, b):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def found(value, expected):
    return any(close(value, e) for e in expected)


def build(m, scratch):
    """Every run of the two analyses, as bundles under `scratch`; and what the reports say."""
    s = Path(scratch)
    fixture = lambda name: f"{FIXTURES}/{name}"  # noqa: E731
    # FREM: construct, fit, draw, report with its draws and joint covariance.
    m.run("frem", "construct", BASE, EVENTS, "--request", fixture("frem-construction-request.json"),
          "--package", s / "frem.model.json", "--overwrite")
    m.run("fit", s / "frem.model.json", EVENTS, "--output", s / "frem.fit.json", "--max-iterations", "300")
    m.run("uncertainty", s / "frem.model.json", EVENTS, "--fit-result", s / "frem.fit.json",
          "--draws", DRAWS, "--output", s / "frem.uncertainty.json")
    frem = ["frem", "report", s / "frem.model.json", EVENTS, "--fit-result", s / "frem.fit.json",
            "--uncertainty", s / "frem.uncertainty.json"]
    m.run(*frem, "--request", fixture("frem-report-request.json"), "--bundle", s / "frem-report")
    # The same report asked for neither draws nor the joint covariance: the insufficient case.
    plain = read(fixture("frem-report-request.json"))
    plain.pop("retain_draws")
    plain.pop("joint_covariance")
    (s / "plain-request.json").write_bytes(json.dumps(plain).encode())
    m.run(*frem, "--request", s / "plain-request.json", "--bundle", s / "frem-report-plain")
    # The search: base fit, COSSAC, the selected structure written and refitted.
    m.run("fit", BASE, EVENTS, "--bundle", s / "base", "--max-iterations", "300")
    m.run("search-covariates", BASE, EVENTS, "--fit-result", s / "base" / "estimates.json",
          "--request", fixture("covariate-search-request.json"), "--bundle", s / "search")
    search = read(s / "search" / "covariate-search.json")
    shutil.copyfile(BASE, s / "selected.model.json")
    for group in search["selected_groups"]:
        m.run("model", "add-covariate-term", s / "selected.model.json", *TERMS[group])
    m.run("fit", s / "selected.model.json", EVENTS, "--bundle", s / "refit", "--max-iterations", "300")
    for fit in ["base", "refit"]:
        m.run("simulate", s / fit / "model" / "package.json", EVENTS, "--fit", s / fit,
              "--replicates", REPLICATES, "--seed", SEED, "--bundle", s / f"{fit}-sim")
    # The interval-only source: a PostRe full model on a draw bank of the base fit.
    postre = [BASE, EVENTS, "--fit-result", s / "base" / "estimates.json", "--request",
              fixture("postre-request.json")]
    m.run("postre", "bank", *postre, "--output", s / "bank.json")
    m.run("postre", "full-model", *postre, "--bank", s / "bank.json", "--bundle", s / "full-model")
    return {
        "frem": read(s / "frem-report" / "frem-report.json"),
        "frem_uncertainty": read(s / "frem.uncertainty.json"),
        "search": search,
        "base": read(s / "base" / "estimates.json"),
        "refit": read(s / "refit" / "estimates.json"),
        "full_model": read(s / "full-model" / "postre-full-model.json"),
    }


def frem_expected(report):
    """The ratios a FREM report states, by series, from the report alone."""
    reached = set()
    marginal, adjusted, unadjusted = [], [], []

    def triple(quantity, exponentiate=False):
        f = math.exp if exponentiate else (lambda x: x)
        q = quantity.get("draw_quantiles")
        return (f(quantity["estimate"]), f(q[0]) if q else None, f(q[-1]) if q else None)

    for subset in report["subsets"]:
        if subset["kind"] != "marginal":
            continue
        for effect in subset["effects"]:
            for contrast in effect["contrasts"]:
                if contrast["ratio"]["estimate"] != 1.0:
                    reached.add(effect["effect"])
                    marginal.append(triple(contrast["ratio"]))
    categorical = report["categorical"]
    for covariate in categorical["covariates"]:
        for contrast in covariate["contrasts"]:
            for effect in contrast["effects"]:
                if effect["effect"] not in reached:
                    continue
                marginal.append(triple(effect["ratio"]))
                for entry in effect["adjusted"]:
                    adjusted.append(triple(entry["shift"], exponentiate=True))
    for entry in categorical["unadjusted_effects"]:
        if entry["effect"] in reached:
            unadjusted.append(triple(entry["shift"], exponentiate=True))
    return {"FREM marginal": marginal, "FREM adjusted for WT": adjusted,
            "FREM unadjusted for the categorical covariates": unadjusted}


def forest_readback(spec, expected):
    """Each estimate layer's rows against `expected[series]` triples."""
    out = []
    for layer in spec["layers"]:
        if layer["role"] != "estimate":
            continue
        rows = rows_of(spec, layer)
        triples = expected.get(layer["name"], [])
        matched = sum(
            1 for row in rows
            if any(close(row["estimate"], e) and (lo is None or close(row["lower"], lo))
                   and (hi is None or close(row["upper"], hi)) for e, lo, hi in triples))
        out.append({
            "series": layer["name"], "plotted": len(rows), "in_report": len(triples), "matched": matched,
            "qualification": (layer.get("interval") or {}).get("qualification", {}).get("state"),
            "qualification_reason": (layer.get("interval") or {}).get("qualification", {}).get("reason"),
        })
    return out


def search_readback(spec, search):
    """Chosen marks against the report's accepted candidates."""
    accepted = {}
    for step in search["steps"]:
        for candidate in step.get("candidates", []):
            if candidate["change"] == step.get("chosen"):
                accepted[candidate["change"]] = candidate["delta_ofv"]
    plotted = {}
    for layer in spec["layers"]:
        if layer["role"] == "estimate":
            for row in rows_of(spec, layer):
                plotted.setdefault(layer["name"], {})[row["change"]] = row["value"]
    chosen = plotted.get("chosen", {})
    all_changes = {c["change"]: abs(c["delta_ofv"]) for step in search["steps"] for c in step.get("candidates", [])}
    threshold = next((layer["geom"]["line"] for layer in spec["layers"] if layer["name"] == "threshold"), {})
    return {
        "statuses_plotted": {name: len(rows) for name, rows in plotted.items()},
        "chosen": sorted(chosen),
        "chosen_values_are_the_reports": all(found(abs(v), [all_changes.get(k)]) for k, v in chosen.items()),
        "threshold_line": threshold.get("x", threshold.get("y")),
        "report_thresholds": sorted({c["threshold"] for step in search["steps"] for c in step.get("candidates", [])}),
        "accepted_in_report": sorted(accepted),
    }


def vpc_readback(spec, summaries):
    """Each model column's observed and simulated values against its named check's summary."""
    out = []
    for label, prefix in [("base", ""), ("refit", "b.")]:
        summary = summaries[label]
        plotted = {}
        for table in spec["tables"]:
            if table["id"].startswith("b.") != (prefix == "b.") or not table["id"].removeprefix("b.").startswith("p"):
                continue
            if set(column(table, "model")) != {label}:
                raise SystemExit(f"table {table['id']} is not all `{label}`")
            index = int(table["id"].removeprefix("b.").removeprefix("p"))
            for stratum, obs, med, lo, hi in zip(*(column(table, n) for n in
                                                  ["stratum", "observed", "median", "lower", "upper"])):
                plotted.setdefault(stratum, {}).setdefault(index, []).append((obs, med, lo, hi))
        cells = matched = 0
        for stratum in summary["strata"]:
            for index in range(len(summary["request"]["quantiles"])):
                for bin_, row in zip(stratum["bins"], plotted[stratum["name"]][index]):
                    simulated = bin_["simulated"][index]
                    expected = (bin_["observed"][index]["value"], simulated["median"], simulated["lower"],
                                simulated["upper"])
                    cells += 4
                    matched += sum(1 for a, b in zip(row, expected) if close(a, b))
        # Where the observed median lies outside the interval of the simulated medians, and on
        # which side: what the page says the base model does and the refit does not.
        median = summary["request"]["quantiles"].index(0.5)
        outside = {}
        for stratum in summary["strata"]:
            above = sum(1 for b in stratum["bins"]
                        if b["observed"][median]["value"] > b["simulated"][median]["upper"])
            below = sum(1 for b in stratum["bins"]
                        if b["observed"][median]["value"] < b["simulated"][median]["lower"])
            outside[stratum["name"]] = {"bins": len(stratum["bins"]), "observed_above": above,
                                        "observed_below": below}
        out.append({"model": label, "observed_median_outside_interval": outside,
                    "model_hash": summary["sources"]["model_hash"][:12],
                    "strata": [s["name"] for s in summary["strata"]], "values": cells, "matched": matched,
                    "replicates": summary["replicates"]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    layer = root / LAYER
    for sub in ["reports", "assets"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "validation/scripts/generate_covariate_plotset_fixtures.py", EVENTS], check=True)
    failures = []

    with tempfile.TemporaryDirectory() as scratch:
        m = Mantra(args.binary, scratch)
        s = Path(scratch)
        reports = build(m, scratch)
        project = s / "project"
        m.json("project", "init", project, "--name", "covariates")
        for name in ["frem-report", "frem-report-plain", "base", "search", "refit", "base-sim", "refit-sim",
                     "full-model"]:
            m.json("project", "record-attempt", "--project", project, "--bundle", s / name, "--name", name)

        request = f"{FIXTURES}/vpc-request.json"
        starter = lambda *a: m.json("project", "starter-plotset", "--project", project, *a)  # noqa: E731
        plotsets = {
            "covariates-frem": starter("--kind", "covariate-frem", "--frem-report", "frem-report", "--fit", "base",
                                       "--simulation", "base-sim", "--vpc-request", request),
            "covariates-search": starter("--kind", "covariate-search", "--search", "search", "--fit", "base",
                                         "--refit", "refit", "--simulation", "base-sim", "--refit-simulation",
                                         "refit-sim", "--full-model", "full-model", "--vpc-request", request),
        }
        # Starters from less: what they cannot write is named, never drawn.
        lesser = {
            "a FREM report with no draws and no joint covariance, and no fit": starter(
                "--kind", "covariate-frem", "--frem-report", "frem-report-plain", "--plotset-name", "frem-plain"),
            "a search with its base fit only": starter(
                "--kind", "covariate-search", "--search", "search", "--fit", "base", "--plotset-name", "search-only"),
        }

        rendering, figures, specs = {}, {}, {}
        for name, plotset in plotsets.items():
            path = s / f"{name}.plotset.json"
            path.write_bytes(json.dumps(plotset).encode())
            checked = m.json("project", "validate-plotset", "--project", project, path)
            m.json("project", "add-plotset", "--project", project, path, "--name", name)
            first = m.json("project", "render-plotset", "--project", project, name, "--export-dir", s / "out" / name)
            second = m.json("project", "render-plotset", "--project", project, name)
            rows = []
            for plot in first["plots"]:
                entry = next(p for p in plotset["plots"] if p["name"] == plot["plot"])
                row = {"plot": plot["plot"], "builder": entry["builder"], "outcome": plot["outcome"],
                       "checks": [c.get("name") or "check" for c in ([entry["check"]] if entry.get("check") else [])
                                  + entry.get("checks", [])]}
                if plot["outcome"] == "written":
                    figure = m.json("project", "show", "--project", project, plot["figure_id"])["manifest"]
                    figures[(name, plot["plot"])] = figure
                    specs[(name, plot["plot"])] = json.loads(object_bytes(project, figure["spec"]))
                    row["formats"] = [e["format"] for e in figure["exports"]]
                else:
                    row["reason"] = plot.get("reason")
                rows.append(row)
            rendering[name] = {
                "valid": checked["valid"], "plots": rows, "written": first["written"], "failed": first["failed"],
                "unchanged_on_second_rendering": second["unchanged"],
                "written_on_second_rendering": second["written"],
                "omitted": plotset.get("omitted", []),
                "omitted_reported_by_validation": checked.get("omitted", []) == plotset.get("omitted", []),
                "omitted_reported_by_rendering": first.get("omitted", []) == plotset.get("omitted", []),
            }
            if first["failed"] or not checked["valid"]:
                failures.append(f"{name}: {first['failed']} plots failed")
            if second["written"] or second["unchanged"] != len(first["plots"]):
                failures.append(f"{name}: a second rendering recorded a figure")

        # The lesser starter rendered: its omitted plots are in no figure.
        lesser_rows = []
        for case, plotset in lesser.items():
            path = s / f"{plotset['name']}.plotset.json"
            path.write_bytes(json.dumps(plotset).encode())
            m.json("project", "add-plotset", "--project", project, path, "--name", plotset["name"])
            rendered = m.json("project", "render-plotset", "--project", project, plotset["name"])
            drawn = {p["plot"] for p in rendered["plots"]}
            omitted = plotset.get("omitted", [])
            lesser_rows.append({"case": case, "drawn": sorted(drawn), "failed": rendered["failed"],
                                "omitted": omitted,
                                "none_drawn": not drawn & {o["name"] for o in omitted}})
            if rendered["failed"] or not omitted or drawn & {o["name"] for o in omitted}:
                failures.append(f"lesser starter `{case}`: {rendered['failed']} failed, omitted {omitted}")

        # ---- the figures against the reports ---------------------------------------------------
        frem_forest = forest_readback(specs[("covariates-frem", "effects-forest")], frem_expected(reports["frem"]))
        combined = specs[("covariates-frem", "effects-combined")]
        ridges = [layer for layer in combined["layers"] if layer["geom"]["kind"] == "polygon"]
        draws = reports["frem"]["contrast_draws"]
        full_expected = {"full model": [tuple(c["ratio"]) for g in reports["full_model"]["groups"]
                                         for c in g["contrasts"]]}
        full_forest = forest_readback(specs[("covariates-search", "effects-forest")], full_expected)
        full_spec = specs[("covariates-search", "effects-forest")]
        search = search_readback(specs[("covariates-search", "search-candidates")], reports["search"])
        matched = figures[("covariates-search", "vpc-matched")]
        summaries = {c["name"]: json.loads(object_bytes(project, c["summary"])) for c in matched["checks"]}
        vpc = vpc_readback(specs[("covariates-search", "vpc-matched")], summaries)
        uncertainty = reports["frem_uncertainty"]

        for row in frem_forest + full_forest:
            if row["plotted"] != row["matched"] or row["plotted"] != row["in_report"]:
                failures.append(f"forest series `{row['series']}`: {row}")
        carried = "qualified" if uncertainty["qualification"]["qualified"] else "unqualified"
        if any(row["qualification"] != carried for row in frem_forest):
            failures.append("the FREM intervals do not carry the uncertainty report's qualification")
        if full_forest[0]["qualification"] != "unqualified":
            failures.append("the full model's interval is not marked unqualified")
        if any(layer["geom"]["kind"] == "polygon" for layer in full_spec["layers"]):
            failures.append("the interval-only source drew a distribution")
        if not ridges or draws["failed_draws"] != 0:
            failures.append("the combined figure has no ridge")
        if set(search["chosen"]) != set(search["accepted_in_report"]) or not search["chosen_values_are_the_reports"]:
            failures.append(f"search statuses: {search}")
        if search["report_thresholds"] != [search["threshold_line"]]:
            failures.append(f"search threshold: {search}")
        for row in vpc:
            if row["values"] == 0 or row["values"] != row["matched"]:
                failures.append(f"matched VPC, {row['model']}: {row}")
        base_out, refit_out = (v["observed_median_outside_interval"] for v in vpc)
        lightest, heaviest = vpc[0]["strata"][0], vpc[0]["strata"][-1]
        total = lambda o: sum(x["observed_above"] + x["observed_below"] for x in o.values())  # noqa: E731
        if not (base_out[lightest]["observed_above"] > 0 and base_out[heaviest]["observed_below"] > 0
                and total(refit_out) < total(base_out)):
            failures.append(f"the matched VPC does not show what the page says: {base_out} against {refit_out}")
        if summaries["base"]["request_digest"] != summaries["refit"]["request_digest"]:
            failures.append("the two checks did not run one request")

        # ---- refusals by name ------------------------------------------------------------------
        unstratified = read(request)
        unstratified.pop("stratify")
        (s / "unstratified.json").write_bytes(json.dumps(unstratified).encode())
        for fit, req, out in [("base", request, "vpc-base.json"), ("refit", s / "unstratified.json", "vpc-refit.json")]:
            m.run("vpc", s / fit / "model" / "package.json", EVENTS, "--fit", s / fit, "--simulation",
                  s / f"{fit}-sim", "--request", req, "--output", s / out)
        refusals = [
            {"case": "a ridgeline of an interval-only source",
             "message": m.refused("plot", "covariate-effects", s / "full-model", "--view", "ridgeline",
                                  "--output", s / "x.json")},
            {"case": "a ridgeline of a FREM report that retained no draws",
             "message": m.refused("plot", "covariate-effects", s / "frem-report-plain", "--view", "ridgeline",
                                  "--output", s / "x.json")},
            {"case": "the joint correlation of a FREM report without its joint covariance",
             "message": m.refused("plot", "covariate-correlation", s / "frem-report-plain", "--view", "joint",
                                  "--output", s / "x.json")},
            {"case": "a matched VPC of two checks under different requests",
             "message": m.refused("plot", "vpc", s / "vpc-base.json", "--against", s / "vpc-refit.json",
                                  "--labels", "base,refit", "--output", s / "x.json")},
        ]

        # ---- every export through the project workflow -----------------------------------------
        verified = m.json("project", "verify-figure", "--project", project)
        exports = sum(len(f["exports"]) for f in figures.values())
        verification = {
            "valid": verified["valid"], "figures": len(verified["figures"]),
            "exports_drawn_again_to_the_same_bytes": sum(
                1 for f in verified["figures"] for c in f["checks"]
                if c["check"].endswith("drawn again to the same bytes") and c["passed"]),
            "exports_of_the_two_starters": exports,
        }
        if not verified["valid"]:
            failures.append("a figure does not verify")
        for (plotset, plot), asset in SHOWN.items():
            shutil.copyfile(s / "out" / plotset / f"{plot}.png", layer / "assets" / asset)

        selected = reports["search"]
        report = {
            "schema_version": "mantra.validation.covariate-plotset/v1alpha1",
            "population": {"events": EVENTS, "subjects": 80, "base_model": BASE,
                           "truth": "CL ~ (WT/70)^0.75, 1.3 times in M; V ~ WT/70"},
            "analyses": {
                "frem": {"objective": reports["frem"]["interpretation"] and "LaplaceContinuous joint p(y, c)",
                         "uncertainty_draws": int(DRAWS), "failed_draws": draws["failed_draws"],
                         "retained_quantities": draws["quantities"],
                         "uncertainty_qualified": uncertainty["qualification"]["qualified"]},
                "search": {"method": selected["method"], "objective": selected["objective"],
                           "selected": selected["selected"], "fits": selected["fits"],
                           "failed_fits": selected["failed_fits"]},
                "base_objective": reports["base"]["objective"],
                "refit_objective": reports["refit"]["objective"],
                "refit_is_the_searchs_selected_fit": math.isclose(
                    reports["refit"]["objective"], selected["fit"]["value"], rel_tol=1e-6),
                "full_model": {"objective": reports["full_model"]["objective"],
                               "maturity": reports["full_model"].get("maturity")},
                "simulations": {"replicates": int(REPLICATES), "seed": int(SEED)},
            },
            "rendering": rendering,
            "lesser_starters": lesser_rows,
            "readback": {
                "frem_forest": frem_forest,
                "combined": {"ridge_layers": len(ridges), "draws": draws["rows"], "failed_draws": draws["failed_draws"]},
                "full_model_forest": full_forest,
                "full_model_distribution_layers": 0,
                "search": search,
                "matched_vpc": vpc,
                "matched_vpc_one_request": summaries["base"]["request_digest"] == summaries["refit"]["request_digest"],
            },
            "refusals": refusals,
            "verification": verification,
        }
        if not report["analyses"]["refit_is_the_searchs_selected_fit"]:
            failures.append("the refit is not the search's selected fit")

    evidence_provenance.stamp(report, root)
    path = layer / "reports" / "covariate_plotset.json"
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path.relative_to(root)}")
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
