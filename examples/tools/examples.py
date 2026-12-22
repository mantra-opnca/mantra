#!/usr/bin/env python3
"""The model example library's harness (issue #236).

    python3 examples/tools/examples.py list
    python3 examples/tools/examples.py check [--tier quick|full] [SLUG ...]
    python3 examples/tools/examples.py refresh [--tier quick|full] [SLUG ...]
    python3 examples/tools/examples.py generate-data [SLUG ...]
    python3 examples/tools/examples.py render [--check]

`check` only verifies; `refresh` rewrites `expected/` and `generate-data` rewrites `events.json`. Every
command an example declares runs the `mantra` binary (`--mantra`, `MANTRA_BIN`, default
`target/release/mantra`) in a temporary directory that is removed afterwards. Nothing here computes a
scientific quantity: the binary does, and this file only compares what it reports.

An example that runs is a regression check, not scientific validation; `examples/README.md` says so.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
MODELS = EXAMPLES / "models"
CATALOG = MODELS / "catalog.toml"
README = EXAMPLES / "README.md"
SCHEMAS = ROOT / "schemas"

CATALOG_SCHEMA = "mantra.example-catalog/v1"
EXAMPLE_SCHEMA = "mantra.example/v1"
MATURITIES = ("runnable", "planned", "blocked")
PROVENANCES = ("reproduced", "adapted", "inspired")
TIERS = ("quick", "full")
GENERATORS = ("simulate", "script", "none")
DATA_KINDS = ("synthetic", "redistributable")
EXAMPLE_KEYS = {
    "schema", "slug", "title", "section", "summary", "tags", "maturity", "provenance", "capabilities",
    "blocking_issues", "blocked_reason", "validation_evidence", "model", "events", "references", "data",
    "workflows", "extra_files", "authoring",
}
WORKFLOW_KEYS = {"name", "tier", "args", "start", "rtol", "atol", "summary", "expect_exit", "expect_stderr",
                 "description", "figure", "timeout"}
# Seconds a workflow's command may take; a workflow may declare a longer `timeout`.
DEFAULT_TIMEOUT = 1800
FIGURE_SUFFIXES = (".svg", ".png")
REFERENCE_KEYS = {"citation", "doi", "pmid", "url", "role"}
DATA_KEYS = {"kind", "license", "generator", "seed", "script", "lloq", "uloq", "description"}
PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_.-]+)\}")
SIMPLE_PLACEHOLDERS = {"model", "events", "dir", "out", "tmp"}
# Fields that describe the run, not the result (a copy of the spirit of
# `validation/scripts/compare_validation_reports.py`'s NOISE, kept here so the library does not import
# validation code).
VOLATILE = re.compile(
    r"seconds|_ms$|_us$|_ns$|millis|elapsed|wall|duration_s|runtime_s|timing|timestamp|generated_at|"
    r"hostname|hardware|^cpu|cores|threads|rustc|git_|commit|bundle_id|created_at|^os$|^arch$|"
    r"cli_args|^path$|^model$|^events$|^output$",
    re.IGNORECASE,
)
SIGNIFICANT = 6  # digits kept for a simulated observation written into events.json


class Failure(Exception):
    """One example's failure, reported with the others."""


# --------------------------------------------------------------------------------------- metadata


def load_toml(path):
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def load_catalog():
    catalog = load_toml(CATALOG)
    if catalog.get("schema") != CATALOG_SCHEMA:
        raise Failure(f"{CATALOG.relative_to(ROOT)}: schema must be {CATALOG_SCHEMA!r}")
    sections = catalog.get("section", [])
    if not sections:
        raise Failure(f"{CATALOG.relative_to(ROOT)}: no [[section]]")
    return sections


def catalog_problems(sections, directories):
    """Every inconsistency between the catalog and the example directories."""
    problems, seen = [], {}
    section_ids = set()
    for section in sections:
        sid = section.get("id")
        if not sid or not section.get("title"):
            problems.append("catalog: a section needs an id and a title")
            continue
        if sid in section_ids:
            problems.append(f"catalog: duplicate section {sid!r}")
        section_ids.add(sid)
        for slug in section.get("examples", []):
            if slug in seen:
                problems.append(f"catalog: duplicate slug {slug!r} (sections {seen[slug]!r} and {sid!r})")
            seen[slug] = sid
    for slug in sorted(set(seen) - set(directories)):
        problems.append(f"catalog: {slug!r} is listed but examples/models/{slug}/ does not exist")
    for slug in sorted(set(directories) - set(seen)):
        problems.append(f"catalog: examples/models/{slug}/ is not listed in catalog.toml")
    return problems, seen


def example_directories():
    return sorted(p.name for p in MODELS.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def validate_example(directory, section_of):
    """The example's metadata, or a list of problems. Checks only what needs no binary."""
    problems = []
    path = directory / "example.toml"
    if not path.exists():
        return None, [f"{directory.name}: missing example.toml"]
    try:
        meta = load_toml(path)
    except tomllib.TOMLDecodeError as error:
        return None, [f"{directory.name}: example.toml does not parse: {error}"]
    name = directory.name
    for key in sorted(set(meta) - EXAMPLE_KEYS):
        problems.append(f"{name}: unknown key {key!r} in example.toml")
    if meta.get("schema") != EXAMPLE_SCHEMA:
        problems.append(f"{name}: schema must be {EXAMPLE_SCHEMA!r}")
    if meta.get("slug") != name:
        problems.append(f"{name}: slug {meta.get('slug')!r} differs from its directory")
    for key in ("title", "summary"):
        if not meta.get(key):
            problems.append(f"{name}: {key} is required")
    if meta.get("section") != section_of.get(name):
        problems.append(f"{name}: section {meta.get('section')!r} differs from the catalog's "
                        f"{section_of.get(name)!r}")
    maturity = meta.get("maturity")
    if maturity not in MATURITIES:
        problems.append(f"{name}: maturity {maturity!r} is not one of {MATURITIES}")
    if meta.get("provenance") not in PROVENANCES:
        problems.append(f"{name}: provenance {meta.get('provenance')!r} is not one of {PROVENANCES}")
    references = meta.get("references", [])
    if not references:
        problems.append(f"{name}: at least one [[references]] entry is required")
    for reference in references:
        for key in sorted(set(reference) - REFERENCE_KEYS):
            problems.append(f"{name}: unknown reference key {key!r}")
        if not reference.get("citation"):
            problems.append(f"{name}: a reference needs a citation")
        if doi := reference.get("doi"):
            if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
                problems.append(f"{name}: {doi!r} is not a DOI (write it without https://doi.org/)")
    for evidence in meta.get("validation_evidence", []):
        if not (ROOT / evidence).exists():
            problems.append(f"{name}: validation evidence {evidence} does not exist")
    if not (directory / "README.md").exists():
        problems.append(f"{name}: missing README.md")
    if maturity in ("planned", "blocked"):
        if not str(meta.get("blocked_reason", "")).strip():
            problems.append(f"{name}: a {maturity} example needs blocked_reason")
        if maturity == "blocked" and not meta.get("blocking_issues"):
            problems.append(f"{name}: a blocked example needs blocking_issues")
        if meta.get("workflows"):
            problems.append(f"{name}: a {maturity} example declares no workflows")
        return meta, problems
    # runnable
    if meta.get("blocked_reason"):
        problems.append(f"{name}: a runnable example has no blocked_reason")
    for key in ("model", "events"):
        if not meta.get(key):
            problems.append(f"{name}: {key} is required for a runnable example")
        elif not (directory / meta[key]).exists():
            problems.append(f"{name}: {key} file {meta[key]} does not exist")
    authoring = meta.get("authoring", {})
    for key in sorted(set(authoring) - {"script"}):
        problems.append(f"{name}: unknown [authoring] key {key!r}")
    if authoring and not (directory / str(authoring.get("script"))).exists():
        problems.append(f"{name}: [authoring] script {authoring.get('script')!r} does not exist")
    for extra in meta.get("extra_files", []):
        if not (directory / extra).exists():
            problems.append(f"{name}: extra file {extra} does not exist")
    data = meta.get("data", {})
    for key in sorted(set(data) - DATA_KEYS):
        problems.append(f"{name}: unknown [data] key {key!r}")
    if data.get("kind") not in DATA_KINDS:
        problems.append(f"{name}: [data] kind {data.get('kind')!r} is not one of {DATA_KINDS}")
    if not data.get("license"):
        problems.append(f"{name}: [data] license is required")
    generator = data.get("generator")
    if generator not in GENERATORS:
        problems.append(f"{name}: [data] generator {generator!r} is not one of {GENERATORS}")
    if generator == "simulate" and not isinstance(data.get("seed"), int):
        problems.append(f"{name}: a simulated data set needs an integer [data] seed")
    if generator == "script":
        script = data.get("script")
        if not script or not (directory / script).exists():
            problems.append(f"{name}: [data] script {script!r} does not exist")
    workflows = meta.get("workflows", [])
    if not workflows:
        problems.append(f"{name}: a runnable example declares at least one [[workflows]]")
    names, figures = {}, set()
    for index, workflow in enumerate(workflows):
        label = workflow.get("name", f"#{index}")
        for key in sorted(set(workflow) - WORKFLOW_KEYS):
            problems.append(f"{name}: workflow {label}: unknown key {key!r}")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", str(workflow.get("name", ""))):
            problems.append(f"{name}: workflow {label}: name must be lower-case letters, digits and '-'")
        if label in names:
            problems.append(f"{name}: duplicate workflow {label!r}")
        tier = workflow.get("tier")
        if tier not in TIERS:
            problems.append(f"{name}: workflow {label}: tier {tier!r} is not one of {TIERS}")
        args = workflow.get("args")
        if not args or not all(isinstance(a, str) for a in args):
            problems.append(f"{name}: workflow {label}: args must be a non-empty list of strings")
            args = []
        for arg in args:
            for token in PLACEHOLDER.findall(arg):
                if token in SIMPLE_PLACEHOLDERS:
                    continue
                if token.endswith(".out") and token[:-4] in names:
                    if tier == "quick" and names[token[:-4]] == "full":
                        problems.append(f"{name}: quick workflow {label} reads the full workflow {token[:-4]}")
                    continue
                problems.append(f"{name}: workflow {label}: unknown placeholder {{{token}}}")
        timeout = workflow.get("timeout", DEFAULT_TIMEOUT)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            problems.append(f"{name}: workflow {label}: timeout must be a positive whole number of seconds")
        expect_exit = workflow.get("expect_exit", 0)
        figure = workflow.get("figure")
        if figure is not None:
            # an image the workflow draws ({out} is the image): compared byte for byte, no summary
            if not (isinstance(figure, str) and figure.startswith("figures/") and figure.endswith(FIGURE_SUFFIXES)):
                problems.append(f"{name}: workflow {label}: figure must be figures/<name>.svg or .png")
            elif not (directory / figure).exists():
                problems.append(f"{name}: workflow {label}: {figure} is missing (run refresh)")
            figures.add(figure)
            names[label] = tier
            continue
        if expect_exit == 0:
            for key in ("rtol", "atol"):
                if not isinstance(workflow.get(key), (int, float)):
                    problems.append(f"{name}: workflow {label}: {key} must be declared")
        elif not workflow.get("expect_stderr"):
            problems.append(f"{name}: workflow {label}: a declared refusal needs expect_stderr")
        if expect_exit == 0 and not (directory / "expected" / f"{label}.json").exists():
            problems.append(f"{name}: workflow {label}: expected/{label}.json is missing (run refresh)")
        names[label] = tier
    figure_workflows = {w.get("name") for w in workflows if w.get("figure") is not None}
    for stale in sorted((directory / "expected").glob("*.json")) if (directory / "expected").exists() else []:
        if stale.stem not in names or stale.stem in figure_workflows:
            problems.append(f"{name}: expected/{stale.name} belongs to no workflow")
    for stale in sorted((directory / "figures").iterdir()) if (directory / "figures").exists() else []:
        if f"figures/{stale.name}" not in figures:
            problems.append(f"{name}: figures/{stale.name} belongs to no workflow")
    return meta, problems


def load_all(slugs=None):
    """(catalog sections, {slug: meta}, problems) over every example, or only the named ones."""
    sections = load_catalog()
    directories = example_directories()
    problems, section_of = catalog_problems(sections, directories)
    metas = {}
    for slug in directories:
        meta, found = validate_example(MODELS / slug, section_of)
        problems.extend(found)
        if meta is not None:
            metas[slug] = meta
    if slugs:
        unknown = sorted(set(slugs) - set(metas))
        if unknown:
            raise Failure(f"unknown example(s): {', '.join(unknown)}")
        # checking named examples reports their problems, not the rest of a library under construction
        problems = [p for p in problems if any(p.startswith(f"{s}:") or f"'{s}'" in p or f"/{s}/" in p
                                               for s in slugs)]
    return sections, metas, problems


# ---------------------------------------------------------------------------------------- binary


def run(mantra, args, cwd=None, timeout=DEFAULT_TIMEOUT):
    done = subprocess.run([str(mantra), *args], capture_output=True, text=True, cwd=cwd, timeout=timeout)
    return done.returncode, done.stdout, done.stderr


def must(mantra, args, what):
    code, out, err = run(mantra, args)
    if code != 0:
        raise Failure(f"{what}: `mantra {' '.join(args)}` exited {code}:\n{err.strip()[-2000:]}")
    return out


# ------------------------------------------------------------------------------------- documents


def schema_index():
    index = {}
    for path in SCHEMAS.glob("*.json"):
        try:
            schema = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(schema, dict) and isinstance(schema.get("$id"), str):
            index[schema["$id"]] = schema
    return index


def schema_problems(document, label, schemas):
    try:
        import jsonschema
    except ImportError:  # the repository's .venv has it; a bare interpreter skips this layer by name
        return [f"{label}: jsonschema is not installed (run through `just` or `uv run`)"]
    version = document.get("schema_version")
    schema = schemas.get(version)
    if schema is None:
        return [f"{label}: no schema under schemas/ has $id {version!r}"]
    errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(document), key=lambda e: list(e.path))
    return [f"{label}: {'/'.join(map(str, e.path)) or '<root>'}: {e.message[:300]}" for e in errors[:5]]


def check_documents(mantra, directory, meta, schemas):
    problems = []
    for key in ("model", "events"):
        path = directory / meta[key]
        try:
            document = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise Failure(f"{meta[key]} is not JSON: {error}") from None
        problems += schema_problems(document, meta[key], schemas)
    if problems:
        raise Failure("schema validation failed:\n  " + "\n  ".join(problems))
    code, out, err = run(mantra, ["model", "check", str(directory / meta["model"])])
    if code != 0:
        raise Failure(f"the model does not compile:\n{(out + err).strip()[-2000:]}")
    must(mantra, ["validate-data", str(directory / meta["events"])], "the events do not validate")
    committed = json.loads(out)["semantic_hash"]
    if script := meta.get("authoring", {}).get("script"):
        check_authoring(mantra, directory, script, committed)


def check_authoring(mantra, directory, script, committed):
    """The authoring script, replayed, writes a package with the committed model's semantic hash."""
    with tempfile.TemporaryDirectory(prefix="mantra-example-authoring-") as work:
        built = Path(work) / "model.json"
        environment = {**os.environ, "MANTRA": str(mantra), "MODEL": str(built)}
        done = subprocess.run(["sh", str(directory / script)], capture_output=True, text=True, cwd=ROOT,
                              env=environment, timeout=300)
        if done.returncode != 0:
            raise Failure(f"the authoring script {script} failed:\n{done.stderr.strip()[-2000:]}")
        report = json.loads(must(mantra, ["model", "check", str(built)], f"the package {script} writes"))
        if report["semantic_hash"] != committed:
            raise Failure(f"{script} writes a model whose semantic hash {report['semantic_hash'][:12]} differs "
                          f"from the committed model's {committed[:12]}")


# ------------------------------------------------------------------------------------------- data


def round_significant(value):
    return float(f"{value:.{SIGNIFICANT}g}")


def dump_events(document):
    """One record per line: reviewable diffs, a small file, canonical bytes."""
    lines = ["{"]
    items = list(document.items())
    for index, (key, value) in enumerate(items):
        comma = "," if index < len(items) - 1 else ""
        if key == "records" and isinstance(value, list):
            lines.append('  "records": [')
            for r_index, record in enumerate(value):
                r_comma = "," if r_index < len(value) - 1 else ""
                lines.append("    " + json.dumps(record, separators=(", ", ": ")) + r_comma)
            lines.append("  ]" + comma)
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value, separators=(', ', ': '))}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def as_design(events, lloq, uloq=None):
    """The events as a design: a censored record the LLOQ or ULOQ rule wrote is an observation again."""
    uloq = uloq or {}
    design = json.loads(json.dumps(events))
    for record in design["records"]:
        if record.get("kind") != "censored_observation":
            continue
        endpoint = record.get("endpoint") or "*"
        direction = record.get("direction", "left")
        if direction == "left" and lloq.get(endpoint) is not None:
            record.pop("lloq", None)
        elif direction == "right" and uloq.get(endpoint) is not None:
            record.pop("uloq", None)
        else:
            continue
        record.pop("direction", None)
        record["kind"] = "observation"
        record["value"] = 0.0
    return design


def apply_lloq(events, lloq, uloq=None):
    """Below `lloq`: a left-censored record. Above `uloq` (an administrative or upper limit): a
    right-censored one. Limits are per endpoint, or `"*"` for every endpoint."""
    uloq = uloq or {}
    for record in events["records"]:
        if record.get("kind") != "observation":
            continue
        endpoint = record.get("endpoint") or "*"
        low, high = lloq.get(endpoint), uloq.get(endpoint)
        if low is not None and record["value"] < low:
            record.pop("value")
            record["kind"] = "censored_observation"
            record["lloq"] = low
        elif high is not None and record["value"] > high:
            record.pop("value")
            record["kind"] = "censored_observation"
            record["direction"] = "right"
            record["uloq"] = high


def simulated_events(mantra, directory, meta, work):
    """The events as the declared generator writes them (not yet compared with the file)."""
    data = meta["data"]
    events_path = directory / meta["events"]
    events = json.loads(events_path.read_text())
    lloq, uloq = data.get("lloq", {}), data.get("uloq", {})
    if data["generator"] == "simulate":
        design = as_design(events, lloq, uloq)
        design_path = work / "design.events.json"
        design_path.write_text(json.dumps(design))
        report_path = work / "simulation.json"
        must(mantra, ["simulate", str(directory / meta["model"]), str(design_path), "--seed", str(data["seed"]),
                      "--threads", "1", "--output", str(report_path)], "data simulation")
        report = json.loads(report_path.read_text())
        simulated = {r["source_row"]: r["simulated_observation"] for r in report["records"]
                     if r.get("replicate", 0) == 0 and r.get("record_state") == "observed"}
        for record in design["records"]:
            if record.get("kind") == "observation":
                if record["source_row"] not in simulated:
                    raise Failure(f"the simulation reported no observation for source_row {record['source_row']}")
                record["value"] = round_significant(simulated[record["source_row"]])
        apply_lloq(design, lloq, uloq)
        return design
    if data["generator"] == "script":
        out = work / "generated.events.json"
        done = subprocess.run([sys.executable, "-I", str(directory / data["script"]), "--output", str(out)],
                              capture_output=True, text=True, cwd=work, timeout=600)
        if done.returncode != 0:
            raise Failure(f"the data script failed:\n{done.stderr.strip()[-2000:]}")
        return json.loads(out.read_text())
    return events


def check_data(mantra, directory, meta, work, write=False):
    if meta["data"]["generator"] == "none":
        return
    text = dump_events(simulated_events(mantra, directory, meta, work))
    events_path = directory / meta["events"]
    if write:
        events_path.write_text(text)
    elif events_path.read_text() != text:
        raise Failure(f"{meta['events']} is not what its generator writes (run generate-data, then review)")


# -------------------------------------------------------------------------------------- workflows


def strip_volatile(value):
    if isinstance(value, dict):
        return {k: strip_volatile(v) for k, v in value.items() if not VOLATILE.search(k)}
    if isinstance(value, list):
        return [strip_volatile(v) for v in value]
    return value


def lookup(document, dotted):
    """`a.b[2].c`, `a.b[*].c` (every element) or `a.b[id=CL].value` (the element whose `id` is CL)."""
    parts = re.findall(r"[^.\[\]]+|\[[^\]]*\]", dotted)
    values = [document]
    for part in parts:
        nxt = []
        for value in values:
            if part.startswith("["):
                inner = part[1:-1]
                if not isinstance(value, list):
                    raise Failure(f"summary path {dotted!r}: {part} applied to a non-list")
                if inner == "*":
                    nxt.extend(value)
                elif "=" in inner:
                    key, wanted = inner.split("=", 1)
                    nxt.extend(v for v in value if isinstance(v, dict) and str(v.get(key)) == wanted)
                else:
                    nxt.append(value[int(inner)])
            else:
                if not isinstance(value, dict) or part not in value:
                    raise Failure(f"summary path {dotted!r}: no field {part!r}")
                nxt.append(value[part])
        values = nxt
    return values[0] if len(values) == 1 and "[*]" not in dotted and "=" not in dotted else values


def stats(values):
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not finite:
        return {"n": len(values), "finite": 0}
    return {"n": len(values), "finite": len(finite), "sum": math.fsum(finite),
            "sum_of_squares": math.fsum(v * v for v in finite), "min": min(finite), "max": max(finite)}


def summarize_simulation(report):
    records = report["records"]
    states = {}
    for record in records:
        states[record.get("record_state", "?")] = states.get(record.get("record_state", "?"), 0) + 1
    etas = [x for r in records for x in (r.get("eta") or [])]
    return {
        "schema_version": report.get("schema_version"),
        "replicates": report.get("provenance", {}).get("replicates"),
        "seed": report.get("provenance", {}).get("seed"),
        "records": len(records),
        "record_states": dict(sorted(states.items())),
        "prediction": stats([r.get("prediction") for r in records]),
        "simulated_observation": stats([r.get("simulated_observation") for r in records
                                        if r.get("simulated_observation") is not None]),
        "eta": stats(etas),
    }


def summarize_evaluation(report):
    return {
        "objective_name": report.get("objective_name"),
        "status": report.get("status"),
        "objective": report.get("objective"),
        "subjects": {k: report.get(k) for k in ("total_subjects", "evaluated_subjects", "failed_subjects")},
        "per_subject": [{"subject": s.get("subject"), "laplace_nll": s.get("laplace_nll"),
                         "conditional_nll": s.get("conditional_nll"), "converged": s.get("converged")}
                        for s in report.get("subjects", [])],
    }


def model_estimates(model):
    scientific = model.get("scientific_model", model)
    out = {"parameters": {p["id"]: p.get("value") for p in scientific.get("parameters", [])}}
    blocks = {}
    for block in scientific.get("random_effects", []):
        if "covariance" in block:
            blocks[block.get("id", "?")] = block["covariance"]
        elif "covariance_cholesky" in block:
            blocks[block.get("id", "?")] = {"cholesky": block["covariance_cholesky"]}
    if blocks:
        out["random_effects"] = blocks
    return out


def summarize_fit(report):
    summary = {k: report.get(k) for k in ("objective_name", "objective", "converged", "optimizer", "latent_structure")
               if k in report}
    if isinstance(report.get("model"), dict):
        summary["estimates"] = model_estimates(report["model"])
        mixture = report["model"].get("population_mixture")
        if isinstance(mixture, dict):
            summary["estimates"]["population_mixture"] = strip_volatile(mixture)
    uncertainty = report.get("uncertainty")
    if isinstance(uncertainty, dict):
        summary["uncertainty"] = {
            "status": uncertainty.get("status"),
            "metric_operator": (uncertainty.get("request") or {}).get("metric_operator"),
            "qualified": (uncertainty.get("qualification") or {}).get("qualified"),
            "standard_errors": {
                row["descriptor"]["parameter"]: (row.get("natural") or {}).get("standard_deviation")
                for row in uncertainty.get("parameter_summaries") or []
                if isinstance(row, dict) and isinstance(row.get("descriptor"), dict)
            },
        }
    if "uncertainty_unavailable" in report:
        summary["uncertainty_unavailable"] = report["uncertainty_unavailable"]
    return summary


def summarize_model_check(report):
    return {k: report.get(k) for k in ("compiles", "semantic_hash", "status")}


def summarize_information(report):
    # what the quantity is (kind, chart, expectation, random-effect and record treatments) as well as its values
    keys = ("kind", "chart", "expectation", "random_effect_treatment", "observation_model", "censoring_treatment",
            "missing_treatment", "regularization", "parameters", "values", "factorization_status")
    return {k: strip_volatile(report.get(k)) for k in keys if k in report}


def summarize_inspect(report):
    return strip_volatile(report)


def summarize_vpc(report):
    """A predictive check's summary: every stratum, bin, observed and simulated statistic and count, and
    its notes; not the request (an input), the sources (paths and digests of inputs) or each stratum's
    observed points (the records of `events.json`, drawn in the figure that `check` compares)."""
    kept = {k: v for k, v in report.items() if k not in ("request", "sources")}
    if isinstance(kept.get("strata"), list):
        kept["strata"] = [{k: v for k, v in stratum.items() if k != "points"} if isinstance(stratum, dict)
                          else stratum for stratum in kept["strata"]]
    return strip_volatile(kept)


def summarize_plot(report):
    """A figure specification: its title, analysis, layers and notes (the drawing is the figure workflow's)."""
    layers = [{"name": layer.get("name"), "role": layer.get("role"), "geom": (layer.get("geom") or {}).get("kind")}
              for layer in report.get("layers", [])]
    return strip_volatile({"schema_version": report.get("schema_version"), "title": report.get("title"),
                           "analysis": report.get("analysis"), "layers": layers, "notes": report.get("notes")})


SUMMARIZERS = {
    "simulate": summarize_simulation,
    "evaluate-population": summarize_evaluation,
    "fit": summarize_fit,
    "model check": summarize_model_check,
    "information": summarize_information,
    "inspect-model": summarize_inspect,
    "vpc": summarize_vpc,
    "nca-check": summarize_vpc,
    "plot": summarize_plot,
}


def command_of(args):
    return f"{args[0]} {args[1]}" if args[0] in ("model", "project", "prior", "frem", "job", "qsp") else args[0]


def figure_command(args):
    """True for `plot <kind>` (a figure specification), which every `plot` builder shares a summary of."""
    return args[0] == "plot" and len(args) > 1 and args[1] not in ("render", "validate", "migrate", "theme")


def summarize(workflow, report):
    if workflow.get("summary"):
        return {path: strip_volatile(lookup(report, path)) for path in workflow["summary"]}
    command = "plot" if figure_command(workflow["args"]) else command_of(workflow["args"])
    summarizer = SUMMARIZERS.get(command)
    if summarizer is None:
        raise Failure(f"workflow {workflow['name']}: `{command}` has no built-in summary; declare `summary` paths")
    return summarizer(report)


def compare(expected, actual, rtol, atol, path="$"):
    """Every place `actual` differs from `expected` beyond the declared tolerance."""
    if isinstance(expected, bool) or isinstance(actual, bool) or expected is None or actual is None:
        return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(expected) and math.isnan(actual):
            return []
        if expected == actual or abs(actual - expected) <= atol + rtol * abs(expected):
            return []
        return [f"{path}: expected {expected!r}, got {actual!r} (rtol {rtol}, atol {atol})"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = [f"{path}.{k}: missing" for k in expected if k not in actual]
        out += [f"{path}.{k}: unexpected" for k in actual if k not in expected]
        for key in expected:
            if key in actual:
                out += compare(expected[key], actual[key], rtol, atol, f"{path}.{key}")
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: expected {len(expected)} items, got {len(actual)}"]
        out = []
        for index, (e, a) in enumerate(zip(expected, actual)):
            out += compare(e, a, rtol, atol, f"{path}[{index}]")
        return out
    return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]


def resolve(arg, values):
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], arg)


def run_workflows(mantra, directory, meta, tier, work, write=False):
    """Run the example's workflows of the tier; returns problems (empty when every one matches)."""
    problems, outputs = [], {}
    selected = [w for w in meta["workflows"] if tier == "full" or w["tier"] == "quick"]
    for workflow in selected:
        name = workflow["name"]
        model = directory / meta["model"]
        if workflow.get("start"):
            model = work / f"{name}.model.json"
            shutil.copyfile(directory / meta["model"], model)
            for parameter, value in workflow["start"].items():
                must(mantra, ["model", "set-parameter", str(model), parameter, f"--value={float(value)!r}"],
                     f"workflow {name}: starting value of {parameter}")
        figure = workflow.get("figure")
        out = work / (f"{name}.out{Path(figure).suffix}" if figure else f"{name}.out.json")
        values = {"model": str(model), "events": str(directory / meta["events"]), "dir": str(directory),
                  "out": str(out), "tmp": str(work)}
        values.update({f"{k}.out": str(v) for k, v in outputs.items()})
        missing = [t for a in workflow["args"] for t in PLACEHOLDER.findall(a) if t not in values]
        if missing:
            problems.append(f"workflow {name}: not run, it reads {', '.join(missing)} of a workflow that failed")
            continue
        args = [resolve(a, values) for a in workflow["args"]]
        started = time.monotonic()
        code, stdout, stderr = run(mantra, args, cwd=work, timeout=workflow.get("timeout", DEFAULT_TIMEOUT))
        seconds = time.monotonic() - started
        expected_exit = workflow.get("expect_exit", 0)
        if code != expected_exit:
            problems.append(f"workflow {name}: exited {code}, expected {expected_exit}:\n"
                            f"{stderr.strip()[-1500:]}")
            continue
        if expected_exit != 0:
            if workflow["expect_stderr"] not in stderr:
                problems.append(f"workflow {name}: stderr lacks {workflow['expect_stderr']!r}:\n{stderr.strip()[-800:]}")
            print(f"    {name}: refused as declared ({seconds:.1f} s)", flush=True)
            continue
        outputs[name] = out
        if figure:
            committed = directory / figure
            if not out.exists():
                problems.append(f"workflow {name}: drew no {out.suffix} file")
            elif write:
                committed.parent.mkdir(exist_ok=True)
                shutil.copyfile(out, committed)
                print(f"    {name}: wrote {figure} ({out.stat().st_size} bytes, {seconds:.1f} s)", flush=True)
            elif not committed.exists() or committed.read_bytes() != out.read_bytes():
                problems.append(f"workflow {name}: the drawing differs from {figure} (refresh it, after "
                                f"checking that the summaries it is drawn from still match)")
            else:
                print(f"    {name}: ok, {figure} identical ({seconds:.1f} s)", flush=True)
            continue
        text = out.read_text() if out.exists() else stdout
        try:
            report = json.loads(text)
        except json.JSONDecodeError:
            problems.append(f"workflow {name}: output is not JSON")
            continue
        try:
            summary = summarize(workflow, report)
        except Failure as error:
            problems.append(str(error))
            continue
        expected_path = directory / "expected" / f"{name}.json"
        if write:
            expected_path.parent.mkdir(exist_ok=True)
            expected_path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
            print(f"    {name}: wrote expected/{name}.json ({seconds:.1f} s)", flush=True)
            continue
        expected = json.loads(expected_path.read_text())
        found = compare(expected, json.loads(json.dumps(summary)), workflow["rtol"], workflow["atol"])
        if found:
            problems.append(f"workflow {name}: differs from expected/{name}.json:\n    " + "\n    ".join(found[:12]))
        else:
            print(f"    {name}: ok ({seconds:.1f} s)", flush=True)
    return problems


# ------------------------------------------------------------------------------------------ render

BEGIN, END = "<!-- catalog:begin -->", "<!-- catalog:end -->"


def first_reference(meta):
    references = meta.get("references", [])
    if not references:
        return ""
    reference = references[0]
    authors = reference["citation"].split(".")[0].replace("|", "/")
    names = [name.strip() for name in authors.split(",")]
    # the first author and the year where the citation gives one ("Mould DR, Upton RN" -> "Mould and Upton")
    surnames = [name.split()[0] for name in names if name]
    text = (surnames[0] if len(surnames) == 1 else f"{surnames[0]} and {surnames[1]}" if len(surnames) == 2
            else f"{surnames[0]} et al.")
    year = re.search(r"\b(19|20)\d\d\b", reference["citation"])
    if year:
        text += f" {year.group(0)}"
    if reference.get("doi"):
        return f"[{text}](https://doi.org/{reference['doi']})"
    if reference.get("url"):
        return f"[{text}]({reference['url']})"
    return text


def rendered_catalog(sections, metas):
    lines = [BEGIN, ""]
    counts = {m: sum(1 for meta in metas.values() if meta.get("maturity") == m) for m in MATURITIES}
    lines.append(f"{counts['runnable']} runnable, {counts['planned']} planned, {counts['blocked']} blocked. "
                 "Generated by `python3 examples/tools/examples.py render`; do not edit by hand.")
    lines.append("")
    for section in sections:
        lines.append(f"### {section['title']}")
        lines.append("")
        if section.get("description"):
            lines.append(section["description"])
            lines.append("")
        lines.append("| Example | Status | Shows | Source |")
        lines.append("|---|---|---|---|")
        for slug in section.get("examples", []):
            meta = metas.get(slug, {})
            status = meta.get("maturity", "?")
            if status == "blocked":
                status += " (" + ", ".join(f"#{i}" for i in meta.get("blocking_issues", [])) + ")"
            summary = meta.get("summary", "").replace("|", "/")
            title = meta.get("title", slug).replace("|", "/")
            lines.append(f"| [{title}](models/{slug}/README.md) | {status}, {meta.get('provenance', '?')} | "
                         f"{summary} | {first_reference(meta)} |")
        lines.append("")
    lines.append(END)
    return "\n".join(lines)


def render(check):
    sections, metas, problems = load_all()
    text = README.read_text()
    if BEGIN not in text or END not in text:
        raise Failure(f"{README.relative_to(ROOT)} lacks the catalog markers")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new = head + rendered_catalog(sections, metas) + tail
    if check:
        if new != text:
            raise Failure("examples/README.md's catalog is stale: run `python3 examples/tools/examples.py render`")
        return
    README.write_text(new)


# -------------------------------------------------------------------------------------------- main


def mantra_binary(argument):
    path = Path(argument or os.environ.get("MANTRA_BIN") or ROOT / "target" / "release" / "mantra")
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists() and path.with_suffix(".exe").exists():
        path = path.with_suffix(".exe")
    if not path.exists():
        raise Failure(f"no mantra binary at {path} (build it: cargo build --release -p mantra-cli)")
    return path


def process(mode, slugs, tier, mantra):
    sections, metas, problems = load_all(slugs)
    if problems:
        print("metadata problems:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        if mode == "check":
            return 1
    chosen = slugs or [s for section in sections for s in section.get("examples", []) if s in metas]
    schemas = schema_index()
    failures, ran, total_started = {}, 0, time.monotonic()
    for slug in chosen:
        meta = metas[slug]
        if meta.get("maturity") != "runnable":
            print(f"{slug}: {meta.get('maturity')} — {meta.get('blocked_reason', '').strip()[:100]}")
            continue
        directory = MODELS / slug
        print(f"{slug}:", flush=True)
        started = time.monotonic()
        work = Path(tempfile.mkdtemp(prefix=f"mantra-example-{slug}-"))
        try:
            check_documents(mantra, directory, meta, schemas)
            if mode == "generate-data":
                check_data(mantra, directory, meta, work, write=True)
                print(f"    wrote {meta['events']}")
                # a regenerated data set invalidates nothing here: refresh the expectations next
                continue
            check_data(mantra, directory, meta, work)
            found = run_workflows(mantra, directory, meta, tier, work, write=(mode == "refresh"))
            if found:
                failures[slug] = found
            ran += 1
        except Failure as error:
            failures[slug] = [str(error)]
        except subprocess.TimeoutExpired as error:
            failures[slug] = [f"timed out: {error}"]
        finally:
            shutil.rmtree(work, ignore_errors=True)
        print(f"  {slug}: {'FAILED' if slug in failures else 'ok'} ({time.monotonic() - started:.1f} s)", flush=True)
    if mode == "check" and not slugs:
        try:
            render(check=True)
        except Failure as error:
            failures["<catalog>"] = [str(error)]
    print(f"\n{ran} example(s), {len(failures)} failed, {time.monotonic() - total_started:.1f} s "
          f"(tier {tier}).")
    for slug, found in failures.items():
        print(f"\nFAILED {slug}:", file=sys.stderr)
        for problem in found:
            print("  " + problem.replace("\n", "\n  "), file=sys.stderr)
    if problems and mode != "check":
        # refresh and generate-data write what was missing (expected files, events): only what is
        # still wrong after they ran counts
        problems = load_all(slugs)[2]
        for problem in problems:
            print(f"still a metadata problem: {problem}", file=sys.stderr)
    return 1 if failures or problems else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mantra", help="the mantra binary (default $MANTRA_BIN or target/release/mantra)")
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("list")
    for mode, default in (("check", "quick"), ("refresh", "full")):
        p = sub.add_parser(mode)
        p.add_argument("--tier", choices=TIERS, default=default)
        p.add_argument("slugs", nargs="*")
    p = sub.add_parser("generate-data")
    p.add_argument("slugs", nargs="*")
    p = sub.add_parser("render")
    p.add_argument("--check", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        if arguments.mode == "list":
            sections, metas, problems = load_all()
            for section in sections:
                print(f"{section['id']}:")
                for slug in section.get("examples", []):
                    meta = metas.get(slug, {})
                    print(f"  {slug:44s} {meta.get('maturity', '?'):9s} {meta.get('title', '')}")
            for problem in problems:
                print(f"problem: {problem}", file=sys.stderr)
            return 1 if problems else 0
        if arguments.mode == "render":
            render(arguments.check)
            return 0
        mantra = mantra_binary(arguments.mantra)
        tier = getattr(arguments, "tier", "full")
        return process(arguments.mode, arguments.slugs, tier, mantra)
    except Failure as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
