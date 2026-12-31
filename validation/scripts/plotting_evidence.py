#!/usr/bin/env python3
"""The plotting evidence of issue #87 (`validation/plotting/README.md`).

Builds every `mantra plot` builder's figure from committed artifacts (a frozen golden run bundle, the
oral event document, the oral simulation replicates), checks each one, renders each as SVG and
PNG under the three built-in themes, renders every one a second time and compares the bytes, and
reads the v1alpha1 fixture through the migration. Writes `validation/plotting/reports/plotting.json`,
the figures under `validation/plotting/figures/` and the light-theme images under
`validation/plotting/assets/`, and fails on any claim the README makes that the run does not hold.

    python3 validation/scripts/plotting_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

THEMES = ["light", "dark", "print"]


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def grid_simulations(binary, scratch):
    """Dense time-grid simulations (issue #87) for the ridgelines: large, so written to scratch;
    their seeds make them reproducible. A simulation report records the threads it ran on and a
    figure names its source by digest, so the thread count is pinned: under `just validation` it is
    otherwise the share of the machine the schedule happened to give this study."""
    single = scratch / "single_grid.json"
    q12h = scratch / "q12h_grid.json"
    run(binary, "simulate", "validation/basic/fixtures/simple_truth.model.json",
        "validation/basic/fixtures/simple_population.events.json", "--replicates", "25", "--seed", "87",
        "--sample-grid", "0:24:0.25", "--threads", "1", "--output", str(single))
    run(binary, "simulate", "validation/basic/fixtures/simple_truth.model.json",
        "validation/plotting/fixtures/q12h.events.json", "--replicates", "25", "--seed", "87",
        "--sample-grid", "0:108:0.25", "--threads", "1", "--output", str(q12h))
    return single, q12h


GEOMETRY_PROBES = {
    "schema_version": "mantra.geometry-request/v1alpha2",
    "information_kind": "population_laplace_nll_observed_hessian",
    "finite_difference_step": 1e-4, "rank_relative_tolerance": 1e-10, "ill_condition_threshold": 1e8,
    "fixed_chart_radius": 0.1, "information_distance": 1.0,
    "information_scaled_chart_radius_cap": 0.5, "weak_direction_count": 2,
    "profile_probes": {"points_per_side": 3},
}


def analysis_inputs(binary, scratch):
    """The artifacts the random-effect, slice and sensitivity views read, made in scratch from
    committed fixtures: a SHASH diagnostics report of the skewed-eta fit, base fits of the weight
    and sex populations (bundles holding their diagnostics and events), a profile over log CL and a
    held two-axis exploration,
    a geometry report with profile probes at the basic fit, and both sensitivity targets."""
    out = {}
    transforms = "validation/random_effect_transforms"
    out["shash"] = scratch / "shash_diagnostics.json"
    run(binary, "diagnostics", f"{transforms}/reports/shash_skew_only.identity.fitted.model.json",
        f"{transforms}/fixtures/shash_skew_only.events.json", "--enable-shash", "--output", str(out["shash"]))
    # Base fits read as files, not bundles: a bundle's id is new every run, and a figure names it.
    for name, model, events in [
        ("weight", "validation/covariates/fixtures/initial_naive.model.json",
         "validation/covariates/fixtures/population.events.json"),
        ("sex", "validation/categorical_covariates/fixtures/initial_sex_naive_ocl.model.json",
         "validation/categorical_covariates/fixtures/population_sex.events.json"),
    ]:
        fit = scratch / f"{name}_fit.json"
        run(binary, "fit", model, events, "--output", str(fit))
        package = json.loads(Path(model).read_text())
        package["scientific_model"] = json.loads(fit.read_text())["model"]
        fitted = scratch / f"{name}_fitted.model.json"
        fitted.write_bytes(json.dumps(package).encode())
        out[name] = scratch / f"{name}_diagnostics.json"
        run(binary, "diagnostics", str(fitted), events, "--output", str(out[name]))
        out[f"{name}_events"] = Path(events)
    # Occasion-level kappas at the committed occasion fit (150 subject-occasions), detail kept.
    occasion = json.loads(Path("validation/iov_lumped_eta/fixtures/initial_occasion.model.json").read_text())
    occasion["scientific_model"] = json.loads(
        Path("validation/iov_lumped_eta/reports/fit_occasion.json").read_text())["model"]
    fitted_occasion = scratch / "occasion_fitted.model.json"
    fitted_occasion.write_bytes(json.dumps(occasion).encode())
    detail = scratch / "occasion_detail.request.json"
    detail.write_bytes(json.dumps({"schema_version": "mantra.occasion-diagnostics-request/v1alpha1",
                                   "include_subject_detail": True}).encode())
    out["kappa"] = scratch / "kappa_diagnostics.json"
    run(binary, "diagnostics", str(fitted_occasion), "validation/iov_lumped_eta/fixtures/population.events.json",
        "--occasion-diagnostics-request", str(detail), "--output", str(out["kappa"]))
    # Group-level kappas: the two-site group design repeated over 24 sites, its observations
    # simulated from the group model (seed 87), diagnosed at the model's values, detail kept.
    design = json.loads(Path("fixtures/one_compartment_iv_bolus_group_iov.events.json").read_text())
    template = [r for r in design["records"] if r["subject"] in ("g0s0", "g0s1")]
    sites = [f"S{i:02d}" for i in range(24)]
    records, row = [], 0
    for i, site in enumerate(sites):
        for k, subject in enumerate(["g0s0", "g0s1"]):
            for r in (dict(x) for x in template if x["subject"] == subject):
                r["subject"], r["source_row"] = f"site{i:02d}-{k}", row
                row += 1
                if r["kind"] == "covariate_value":
                    r["value"] = site
                records.append(r)
    design["records"] = records
    design["covariates"][0]["value"]["levels"] = sites
    group_model = "fixtures/one_compartment_iv_bolus_group_only.model.json"
    sites_events = scratch / "sites.events.json"
    sites_events.write_bytes(json.dumps(design).encode())
    simulated = scratch / "sites.simulation.json"
    run(binary, "simulate", group_model, str(sites_events), "--replicates", "1", "--seed", "87",
        "--output", str(simulated))
    values = {(r["subject"], r["source_row"]): r.get("simulated_observation")
              for r in json.loads(simulated.read_text())["records"]}
    for r in design["records"]:
        if r["kind"] == "observation" and values.get((r["subject"], r["source_row"])) is not None:
            r["value"] = values[(r["subject"], r["source_row"])]
    sites_events.write_bytes(json.dumps(design).encode())
    group_detail = scratch / "group_detail.request.json"
    group_detail.write_bytes(json.dumps({"schema_version": "mantra.group-diagnostics-request/v1alpha1",
                                         "include_group_detail": True}).encode())
    out["group"] = scratch / "group_diagnostics.json"
    run(binary, "diagnostics", group_model, str(sites_events), "--group-diagnostics-request",
        str(group_detail), "--output", str(out["group"]))
    explore = "validation/explore/fixtures"
    for name, request in [("profile", "cl_profile"), ("two_axis", "two_axis_held")]:
        bundle = scratch / name
        run(binary, "explore", f"{explore}/simple.model.json", f"{explore}/simple.events.json",
            f"{explore}/{request}.request.json", "--bundle", str(bundle))
        # The report and its point table as files: the bundle's id is new every run.
        out[name] = bundle / "report.json"
        out[f"{name}_points"] = bundle / "points.ndjson"
    fit = scratch / "basic_fit.json"
    run(binary, "fit", "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json", "--output", str(fit))
    package = json.loads(Path("validation/basic/fixtures/simple_initial.model.json").read_text())
    package["scientific_model"] = json.loads(fit.read_text())["model"]
    fitted = scratch / "basic_fitted.model.json"
    fitted.write_bytes(json.dumps(package).encode())
    request = scratch / "probes.request.json"
    request.write_bytes(json.dumps(GEOMETRY_PROBES).encode())
    out["geometry"] = scratch / "geometry.json"
    run(binary, "geometry", str(fitted), "validation/basic/fixtures/simple_population.events.json",
        "--request", str(request), "--output", str(out["geometry"]))
    for target in ["metrics", "trajectory"]:
        out[f"sensitivity_{target}"] = scratch / f"sensitivity_{target}.json"
        run(binary, "explore-sensitivity", f"{explore}/simple.model.json", f"{explore}/simple.events.json",
            f"{explore}/sensitivity_{target}.request.json", "--output", str(out[f"sensitivity_{target}"]))
    return out


def analysis_views(inputs):
    """The close-out views of issue #87: the random effects against their prior, records of two
    endpoints in panels, a project comparison, geometry slices and spectra, sensitivities."""
    i = {k: str(v) for k, v in inputs.items()}
    store = "validation/project/fixtures/store"
    return [
        ("random_effects", ["random-effects", i["shash"]]),
        ("random_effects_qq", ["random-effects", i["shash"], "--view", "qq", "--layout", "overlay"]),
        ("random_effects_weight", ["random-effects", i["weight"], "--view", "covariate", "--covariate", "WT",
                                   "--events", i["weight_events"]]),
        ("random_effects_sex", ["random-effects", i["sex"], "--view", "covariate", "--covariate", "SEX",
                                "--events", i["sex_events"]]),
        ("random_effects_kappa", ["random-effects", i["kappa"], "--level", "occasion"]),
        ("random_effects_group", ["random-effects", i["group"], "--level", "group", "--view", "qq"]),
        ("residuals_by_endpoint", ["residuals", "validation/plotting/fixtures/multi_endpoint_diagnostics.json"]),
        ("comparison_estimates", ["comparison", "--project", store, "compared"]),
        ("comparison_subjects", ["comparison", "--project", store, "compared", "--view", "subjects"]),
        ("profile_slice", ["slice", i["profile"], "--points", i["profile_points"]]),
        ("surface_slice", ["slice", i["two_axis"], "--points", i["two_axis_points"]]),
        # The contour views of the same surface (issue #351; validation/contours/ is their evidence).
        *[("surface_" + view.replace("-", "_"),
           ["slice", i["two_axis"], "--points", i["two_axis_points"], "--view", view])
          for view in ["contours", "filled-contours", "tiles-contours", "gradient-contours"]],
        ("geometry_spectrum", ["spectrum", i["geometry"]]),
        ("geometry_probes", ["slice", i["geometry"]]),
        ("sensitivity_trajectory", ["sensitivity", i["sensitivity_trajectory"]]),
        ("sensitivity_tornado", ["sensitivity", i["sensitivity_metrics"], "--view", "tornado", "--metric", "auc"]),
    ]


def ridgelines(single, q12h):
    common = ["--time-unit", "h", "--unit", "mg/L", "--overlap", "4", "--points", "96"]
    pair = ["--source", f"first dose={q12h}", "--source", f"steady state={q12h}",
            "--window", "first dose=0:12", "--window", "steady state=96:108"]
    return [
        ("ridgeline", ["ridgeline", "--source", f"single dose={single}", *common]),
        ("ridgeline_first_vs_steady", ["ridgeline", *pair, *common]),
        ("ridgeline_panels", ["ridgeline", *pair, *common, "--layout", "panels"]),
    ]


def builds(root):
    # A frozen copy of the golden run bundle: `just validation` rewrites the original with a new
    # bundle id each run, which every footer and SVG metadata would carry.
    bundle = "validation/plotting/fixtures/golden_bundle"
    diagnostics = json.loads((root / bundle / "diagnostics.json").read_text())
    subject = diagnostics["subjects"][0]["subject"]
    events = "fixtures/one_compartment_oral.events.json"
    first = json.loads((root / events).read_text())["records"][0]["subject"]
    # Frozen copies, like the golden bundle: the studies that write the originals run in the same
    # validation graph, and each run records the threads it was given, which the gate puts back
    # only after this study has read (and hashed) them.
    simulation = "validation/plotting/fixtures/oral_simulation_replicates.json"
    return [
        ("timeline", ["timeline", events, "--subject", first]),
        ("observations", ["observations", bundle, "--diagnostics", bundle, "--subject", subject]),
        ("cwres_vs_time", ["residuals", bundle, "--kind", "cwres", "--against", "time"]),
        ("cwres_vs_prediction", ["residuals", bundle, "--kind", "cwres", "--against", "prediction"]),
        ("shrinkage", ["shrinkage", bundle]),
        ("simulation", ["simulation", simulation, "--replicate", "0"]),
        ("fit_trace", ["trace", bundle]),
        # Issue #487: two samplers' short runs of one posterior on one scale; both unqualified.
        *[(f"posterior_trace_{name}",
           ["posterior-trace", f"validation/plotting/fixtures/posterior_{name}.json", "--coordinate", "CL",
            "--transform", "natural", "--label", "Clearance (L/h)", "--y-min", "2.5", "--y-max", "7"])
          for name in ["nuts", "metropolis_gibbs"]],
        ("residual_histogram", ["residual-histogram", bundle, "--kind", "cwres"]),
        ("residual_qq", ["residual-qq", bundle, "--kind", "cwres"]),
        ("forest", ["forest", bundle, "--level", "0.95"]),
        ("correlation", ["correlation", bundle]),
        ("spectrum", ["spectrum", bundle]),
        ("trajectories", ["trajectories", simulation, "--limit", "40"]),
        ("envelope", ["envelope", simulation, "--minimum", "10"]),
    ]


# --- An independent check of the themes' accessibility (WCAG 2.2, Machado et al. 2009) -------

def _linear(c):
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(hexcolor):
    h = hexcolor.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _luminance(hexcolor):
    r, g, b = (_linear(c) for c in _rgb(hexcolor))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def _lab(linear):
    r, g, b = linear
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116  # noqa: E731
    return (116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z)))


def _simulate(hexcolor, vision):
    linear = [_linear(c) for c in _rgb(hexcolor)]
    if vision == "normal":
        return linear
    m = MACHADO[vision]
    return [min(1.0, max(0.0, sum(m[i][k] * linear[k] for k in range(3)))) for i in range(3)]


def min_delta_e(palette):
    worst = (float("inf"), None)
    for vision in ["normal", "protan", "deutan", "tritan"]:
        for i in range(len(palette)):
            for j in range(i + 1, len(palette)):
                a, b = _lab(_simulate(palette[i], vision)), _lab(_simulate(palette[j], vision))
                d = sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5
                if d < worst[0]:
                    worst = (d, f"{palette[i]} / {palette[j]} ({vision})")
    return worst


def accessibility(binary):
    out = []
    for theme in THEMES:
        t = json.loads(run(binary, "plot", "theme", theme))
        c, bg = t["colors"], t["colors"]["background"]
        palette = t["palette"]["qualitative"]
        distinct = list(dict.fromkeys(palette))
        worst = min_delta_e(distinct) if theme != "print" else (None, "greys only: told apart by shape and dash")
        out.append({
            "theme": theme,
            "background": bg,
            "text": round(contrast(c["text"], bg), 2),
            "muted": round(contrast(c["muted"], bg), 2),
            "axis": round(contrast(c["axis"], bg), 2),
            "palette_minimum": round(min(contrast(p, bg) for p in palette), 2),
            "palette_minimum_colour": min(palette, key=lambda p: contrast(p, bg)),
            "cvd_minimum_delta_e": None if worst[0] is None else round(worst[0], 1),
            "cvd_closest_pair": worst[1],
        })
    return out


# --- Theme variants: one theme contract over every figure ---------------------------------------

# A variant is a built-in theme and the merge patches applied to it in order
# (`validation/plotting/fixtures/themes/`). Each concern is its own patch, so they compose.
VARIANTS = [
    ("light", "light", [], "built-in default"),
    ("dark", "dark", [], "built-in"),
    ("print", "print", [], "built-in, greys only"),
    ("journal", "light", ["compact", "bare_footer"], "small type, no grid, legend below; footer trimmed to "
     "what traces the figure, notes and watermark off"),
    ("slides", "light", ["large_type", "warm_palette"], "large type and thick lines, legend below, notes "
     "counted; a warm background and Paul Tol's palette"),
]
# Different kinds of figure: lines and points with a legend, intervals with half-eyes and long notes,
# a diverging fill, and filled densities.
VARIANT_FIGURES = [
    ("observations", "validation/plotting/figures/observations.figure.json"),
    ("forest_relative", "validation/plotting/catalog/forest_relative.figure.json"),
    ("tiles", "validation/plotting/catalog/tiles.figure.json"),
    ("ridgeline_first_vs_steady", None),
]


def svg_metadata(svg):
    text = svg.decode()
    start = text.index("<![CDATA[", text.index('<metadata id="mantra-provenance">')) + len("<![CDATA[")
    end = text.index("]]></metadata>", start)
    return json.loads(text[start:end].replace("]]]]><![CDATA[>", "]]>"))


def svg_escape(text):
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


def printed_notes(svg, notes):
    """The notes whose opening words are drawn as text, outside the metadata."""
    text = svg.decode()
    start = text.index('<metadata id="mantra-provenance">')
    body = text[:start] + text[text.index("</metadata>", start):]
    return sum(1 for n in notes if f">{svg_escape(n[:16])}" in body)


def variants(binary, root, layer, scratch):
    themes_dir = layer / "fixtures" / "themes"
    out = []
    for name, base, patches, description in VARIANTS:
        patch_args = []
        for p in patches:
            patch_args += ["--theme-patch", str((themes_dir / f"{p}.json").relative_to(root))]
        renders = []
        for figure, spec in VARIANT_FIGURES:
            spec = spec or str(scratch / f"{figure}.figure.json")
            size = ["--width", "720", "--height", "860"] if figure.startswith("ridgeline") else []
            common = ["plot", "render", spec, *size, "--theme", base, *patch_args,
                      "--status", "draft", "--watermark", "DRAFT"]
            svg_path = scratch / f"v-{name}-{figure}.svg"
            png_path = layer / "assets" / f"theme_{name}_{figure}.png"
            svg_record = json.loads(run(binary, *common, "--format", "svg", "--output", str(svg_path)))
            png_record = json.loads(run(binary, *common, "--format", "png", "--output", str(png_path)))
            svg = svg_path.read_bytes()
            metadata = svg_metadata(svg)
            renders.append({
                "figure": figure,
                "title": json.loads(Path(spec).read_text())["title"],
                "figure_digest": svg_record["figure_digest"],
                "theme_digest": svg_record["theme_digest"],
                "png_theme_digest": png_record["theme_digest"],
                "png_bytes": png_record["byte_size"],
                "notes_in_metadata": len(metadata["notes"]),
                "printed_notes": printed_notes(svg, metadata["notes"]),
                "counted_notes": "in the figure&#39;s metadata" in svg.decode(),
                "metadata_patches": len(metadata["theme"]["patches"]),
                "metadata_base": metadata["theme"]["base"],
                "footer": metadata["footer"],
            })
        out.append({"name": name, "base": base, "patches": patches, "description": description,
                    "renders": renders})
    return out


# Figures of several panels with notes need a larger page than the default 720 x 480.
SIZES = {
    "geometry_probes": ["--width", "900", "--height", "760"],
    "random_effects": ["--width", "900", "--height", "520"],
    "random_effects_weight": ["--width", "900", "--height", "520"],
    "random_effects_sex": ["--width", "900", "--height", "520"],
    "residuals_by_endpoint": ["--width", "900", "--height", "520"],
}

LABEL_FIGURES = ["forest", "correlation", "random_effects"]


def display_labels(binary, root, layer, scratch):
    """Each figure drawn under the `greek` display labels (and their ASCII form): what was
    substituted, that the drawing shows it and never the exact id, and that the figure's digest
    and the metadata's provenance are the exact figure's."""
    out = []
    for figure in LABEL_FIGURES:
        spec = str((layer / "figures" / f"{figure}.figure.json").relative_to(root))
        plain_path = scratch / f"labels-plain-{figure}.svg"
        size = SIZES.get(figure, [])
        plain = json.loads(run(binary, "plot", "render", spec, *size, "--format", "svg", "--output", str(plain_path)))
        for patch in ["greek_labels", "ascii_labels"]:
            patch_path = str((layer / "fixtures" / "themes" / f"{patch}.json").relative_to(root))
            svg_path = scratch / f"labels-{patch}-{figure}.svg"
            record = json.loads(run(binary, "plot", "render", spec, *size, "--format", "svg", "--theme-patch",
                                    patch_path, "--output", str(svg_path)))
            if patch == "greek_labels":
                run(binary, "plot", "render", spec, *size, "--format", "png", "--theme-patch", patch_path,
                    "--output", str(layer / "assets" / f"labels_{figure}.png"))
            svg = svg_path.read_bytes()
            text = svg.decode()
            start = text.index('<metadata id="mantra-provenance">')
            body = text[:start] + text[text.index("</metadata>", start):]
            metadata = svg_metadata(svg)
            applied = record.get("display_labels", [])
            out.append({
                "figure": figure,
                "patch": patch,
                "substitutions": [{"exact": a["exact"], "shown": a["shown"]} for a in applied],
                "shown_drawn": all(f">{svg_escape(a['shown'])}<" in body or svg_escape(a["shown"]) in body
                                   for a in applied),
                "exact_drawn": [a["exact"] for a in applied if f">{svg_escape(a['exact'])}<" in body],
                "figure_digest_unchanged": record["figure_digest"] == plain["figure_digest"],
                "metadata_lists_them": len(metadata.get("display_labels", [])) == len(applied),
                "metadata_provenance_exact": metadata["provenance"] == svg_metadata(plain_path.read_bytes())["provenance"],
            })
    return out


def label_failures(entries):
    failures = []
    for e in entries:
        where = f"labels {e['figure']} {e['patch']}"
        if not e["substitutions"]:
            failures.append(f"{where}: no id was substituted")
        if not e["shown_drawn"]:
            failures.append(f"{where}: a substitution is not drawn")
        if e["exact_drawn"]:
            failures.append(f"{where}: exact ids still drawn: {e['exact_drawn']}")
        if not (e["figure_digest_unchanged"] and e["metadata_lists_them"] and e["metadata_provenance_exact"]):
            failures.append(f"{where}: the figure, its metadata or its provenance is not the exact one")
    return failures


def variant_failures(theme_variants):
    failures = []
    digests = {v["name"]: {r["theme_digest"] for r in v["renders"]} for v in theme_variants}
    for name, ds in digests.items():
        if len(ds) != 1:
            failures.append(f"variant {name}: one theme resolved to {len(ds)} digests")
    if len({d for ds in digests.values() for d in ds}) != len(theme_variants):
        failures.append("two theme variants resolve to the same theme")
    for figure, _ in VARIANT_FIGURES:
        rows = [r for v in theme_variants for r in v["renders"] if r["figure"] == figure]
        if len({r["figure_digest"] for r in rows}) != 1:
            failures.append(f"{figure}: a theme changed the figure's digest")
        if len({r["notes_in_metadata"] for r in rows}) != 1:
            failures.append(f"{figure}: a theme changed the notes the metadata keeps")
    for v in theme_variants:
        for r in v["renders"]:
            if r["png_theme_digest"] != r["theme_digest"]:
                failures.append(f"{v['name']} {r['figure']}: the PNG and SVG resolved different themes")
            if r["metadata_patches"] != len(v["patches"]) or r["metadata_base"] != v["base"]:
                failures.append(f"{v['name']} {r['figure']}: the metadata does not name the theme's base and patches")
            hidden = v["name"] == "journal"
            counted = v["name"] == "slides"
            expected = 0 if hidden or counted else r["notes_in_metadata"]
            if r["printed_notes"] != expected:
                failures.append(f"{v['name']} {r['figure']}: {r['printed_notes']} of {r['notes_in_metadata']} notes printed")
            if r["counted_notes"] != (counted and r["notes_in_metadata"] > 0):
                failures.append(f"{v['name']} {r['figure']}: the note count line is {'missing' if counted else 'printed'}")
    if not any(r["notes_in_metadata"] for v in theme_variants for r in v["renders"] if v["name"] == "journal"):
        failures.append("no journal figure has a note for the metadata to keep")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    layer = root / "validation" / "plotting"
    for sub in ["figures", "assets", "reports"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    binary = args.binary
    figures = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        single, q12h = grid_simulations(binary, scratch)
        inputs = analysis_inputs(binary, scratch)
        for name, command in builds(root) + ridgelines(single, q12h) + analysis_views(inputs):
            # A ridgeline's figure is large; it is kept beside its gridded simulation in scratch.
            figure_dir = scratch if name.startswith("ridgeline") else layer / "figures"
            figure_path = figure_dir / f"{name}.figure.json"
            spec = str(figure_path.relative_to(root)) if figure_dir != scratch else str(figure_path)
            run(binary, "plot", *command, "--output", spec)
            figure = json.loads(figure_path.read_text())
            validated = json.loads(run(binary, "plot", "validate", spec))
            renders = []
            for theme in THEMES:
                for fmt in ["svg", "png"]:
                    first = scratch / f"{name}-{theme}-1.{fmt}"
                    second = scratch / f"{name}-{theme}-2.{fmt}"
                    size = ["--width", "720", "--height", "860"] if name.startswith("ridgeline") else SIZES.get(name, [])
                    record = json.loads(run(binary, "plot", "render", spec, *size,
                                            "--format", fmt, "--theme", theme, "--output", str(first)))
                    run(binary, "plot", "render", spec, *size,
                        "--format", fmt, "--theme", theme, "--output", str(second))
                    a, b = first.read_bytes(), second.read_bytes()
                    if theme == "light":
                        (layer / "assets" / f"{name}.{fmt}").write_bytes(a)
                    renders.append({
                        "theme": theme,
                        "format": fmt,
                        "bytes": len(a),
                        "byte_digest": digest(a),
                        "identical_on_rerun": a == b,
                        "record_digest_matches": record["byte_digest"] == digest(a),
                        "figure_digest": record["figure_digest"],
                        "theme_digest": record["theme_digest"],
                        "rendered_notes": record.get("rendered_notes", []),
                    })
            # Rows of the tables the layers draw: every record a mark stands for.
            drawn = {layer.get("table") for layer in figure["layers"] if layer.get("table")}
            rows = sum(
                len(table["columns"][0]["values"].get("data", table["columns"][0]["values"].get("codes", [])))
                for table in figure.get("tables", [])
                if table["id"] in drawn and table["columns"]
            )
            shown = [c.replace(str(scratch) + "/", "<scratch>/") for c in command]
            figures.append({
                "name": name,
                "command": "mantra plot " + " ".join(shown),
                "analysis": figure.get("analysis"),
                "title": figure["title"],
                "valid": validated["valid"],
                "figure_digest": validated["digest"],
                "layers": len(figure["layers"]),
                "tables": len(figure.get("tables", [])),
                "rows": rows,
                "notes": figure.get("notes", []),
                "sources": figure["provenance"].get("sources", []),
                "renders": renders,
            })
        # The catalog (issue #87, slice 2): figures written by the `plot_catalog` example from the
        # builders' API, each checked and rendered under every theme twice.
        subprocess.run(["./target/release/examples/plot_catalog"], check=True, capture_output=True)
        catalog = []
        for path in sorted((layer / "catalog").glob("*.figure.json")):
            name = path.name[: -len(".figure.json")]
            validated = json.loads(run(binary, "plot", "validate", str(path.relative_to(root))))
            identical = 0
            renders = 0
            for theme in THEMES:
                for fmt in ["svg", "png"]:
                    a_path, b_path = scratch / f"c-{name}-{theme}-1.{fmt}", scratch / f"c-{name}-{theme}-2.{fmt}"
                    for target in (a_path, b_path):
                        run(binary, "plot", "render", str(path.relative_to(root)), "--format", fmt,
                            "--theme", theme, "--output", str(target))
                    a, b = a_path.read_bytes(), b_path.read_bytes()
                    renders += 1
                    identical += a == b
                    if theme == "light" and fmt == "png":
                        (layer / "assets" / f"catalog_{name}.png").write_bytes(a)
            figure = json.loads(path.read_text())
            catalog.append({
                "name": name,
                "analysis": figure.get("analysis"),
                "title": figure["title"],
                "valid": validated["valid"],
                "layers": [f"{l['geom']['kind']}" for l in figure["layers"]],
                "stats": sorted({l["stat"]["transform"] for l in figure["layers"] if "stat" in l}),
                "positions": sorted({l["position"]["kind"] for l in figure["layers"] if "position" in l}),
                "fill": (figure.get("fill") or {}).get("kind"),
                "panels": validated.get("panels"),
                "renders": renders,
                "identical": identical,
            })
        theme_variants = variants(binary, root, layer, scratch)
        labels = display_labels(binary, root, layer, scratch)
        # The v1alpha1 fixture, read through the migration.
        old = "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json"
        migrated_path = scratch / "migrated.json"
        run(binary, "plot", "migrate", old, "--output", str(migrated_path))
        migrated = json.loads(migrated_path.read_text())
        validated = json.loads(run(binary, "plot", "validate", old))
    report = {
        "schema": "mantra.plotting-evidence/v1alpha1",
        "figures": figures,
        "migration": {
            "source": old,
            "source_schema_version": validated["schema_version"],
            "migrated_schema_version": migrated["schema_version"],
            "valid": validated["valid"],
            "migrated": validated["migrated"],
            "layers": len(migrated["layers"]),
        },
        "themes": THEMES,
        "catalog": catalog,
        "theme_variants": theme_variants,
        "display_labels": labels,
        "accessibility": accessibility(binary),
    }
    evidence_provenance.stamp(report, root)
    # What the README states.
    failures = []
    for figure in figures:
        if not figure["valid"]:
            failures.append(f"{figure['name']} is not a valid figure")
        for r in figure["renders"]:
            if not r["identical_on_rerun"]:
                failures.append(f"{figure['name']} {r['theme']} {r['format']} differs on a second render")
            if not r["record_digest_matches"]:
                failures.append(f"{figure['name']} {r['theme']} {r['format']}: the record's digest is not the file's")
            if r["figure_digest"] != figure["figure_digest"]:
                failures.append(f"{figure['name']}: a render names another figure")
    for entry in catalog:
        if not entry["valid"] or entry["identical"] != entry["renders"]:
            failures.append(f"catalog {entry['name']}: valid {entry['valid']}, {entry['identical']}/{entry['renders']} identical")
    for a in report["accessibility"]:
        if a["text"] < 4.5 or a["muted"] < 4.5 or a["axis"] < 3.0 or a["palette_minimum"] < 3.0:
            failures.append(f"theme {a['theme']} misses a WCAG contrast minimum")
        if a["cvd_minimum_delta_e"] is not None and a["cvd_minimum_delta_e"] < 15.0:
            failures.append(f"theme {a['theme']}: palette colours closer than ΔE 15 under simulated CVD")
    failures += variant_failures(theme_variants)
    failures += label_failures(labels)
    if not report["migration"]["valid"] or report["migration"]["migrated_schema_version"] != "mantra.plot-spec/v1alpha2":
        failures.append("the v1alpha1 fixture does not migrate")
    (layer / "reports" / "plotting.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("plotting evidence: " + "; ".join(failures))
    print(f"plotting evidence: {len(figures)} figures, {sum(len(f['renders']) for f in figures)} renders, all identical on rerun")


if __name__ == "__main__":
    main()
