#!/usr/bin/env python3
"""`mantra document` (issue #384): committed request documents rebuilt with no handwritten JSON.

Each target is a document another study commits and reads: a data binding, the four VPC request
families, a figure, a theme, a plotset and, for generality, a model-integrated-evidence
bioequivalence request. Each is rebuilt from `mantra document new` by typed commands alone:
`choose` where the schema has a union, `set` with the value's kind (`--string`, `--number`,
`--integer`, `--boolean`, `--null`), `insert` per array element. Which command to type is read
from `mantra document show --schema` at each pointer, never from the target's file; the walk is the
same for every contract, so a contract the catalog registers is built the same way with no new
code. The claims, checked here and failing the run:

- the export is the target, value for value and kind for kind (`1` and `1.0` differ);
- the export passes its existing consumer (`bind-data`, `vpc`, `plot render`, `plot theme`,
  `project check-plotset`, or the consumer's check where its run needs a fit);
- the R package builds the same document from R values (`mantra_document_fill()`), and its export
  is the CLI's byte for byte;
- a guided session (`mantra document prompt`) answered with plain words exports the same bytes;
- every refusal the issue names is reported with its pointer and repair, and writes nothing;
- the coverage matrix: every registered contract with its role, how it is authored or why not,
  its check layers, consumers and described fields, and the schema keywords the catalog uses.

No moderated usability study was run (owner decision on issue #384): these scripted transcripts
are the evidence. The report names paths by a placeholder so two runs write the same bytes.

    document_authoring.py ROOT [--mantra PATH] [--no-r]

Needs the release binary (`cargo build --release -p mantra-cli`) and, for the R part, the
installed R package (`R CMD INSTALL bindings/r`).
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

SCHEMA = "mantra.document-authoring-report/v1alpha1"
REPORT = "validation/document_authoring/reports/document_authoring.json"

BINDING = "fixtures/one_compartment_oral.binding.json"
BINDING_CSV = "fixtures/one_compartment_oral.csv"
VPC_MODEL = "validation/plotting/fixtures/golden_bundle/model/package.json"
VPC_EVENTS = "validation/plotting/fixtures/golden_bundle/events.json"
VPC_FIT = "validation/plotting/fixtures/golden_bundle"

# Each workflow: the catalog key, the committed target, and how its consumer reads the export.
WORKFLOWS = [
    ("binding", "data-binding", BINDING),
    ("vpc", "vpc-request", "validation/vpc/fixtures/requests/vpc.json"),
    ("vpc-binless", "vpc-request", "validation/vpc/fixtures/requests/binless_kernel.json"),
    ("vpc-categorical", "categorical-vpc-request",
     "validation/vpc/fixtures/requests/categorical_counts_stratified.json"),
    ("vpc-survival", "survival-vpc-request", "validation/vpc/fixtures/requests/survival.json"),
    ("vpc-derived", "derived-metric-vpc-request", "validation/vpc/fixtures/requests/derived.json"),
    ("figure", "plot-spec", "validation/plotting/figures/shrinkage.figure.json"),
    ("theme", "plot-theme", "validation/plotting/fixtures/theme_light.json"),
    ("plotset", "plotset", "validation/plotsets/fixtures/plotset.json"),
    ("generality", "mie-bioequivalence-request",
     "validation/mie_bioequivalence/fixtures/typical.mie-request.json"),
]


class Failure(Exception):
    pass


def differences(exported, target, pointer="", widened=None):
    """Where the export is not the target as JSON, kind for kind (an integer is not a double),
    key order aside. A whole number the target writes as an integer where the export has the same
    double goes to `widened`: the field holds a double, and its owner writes `6` as `6.0`."""
    found = []
    if isinstance(exported, float) and isinstance(target, int) and not isinstance(target, bool) \
            and exported == target and widened is not None:
        widened.append(pointer)
        return found
    if type(exported) is not type(target):
        return [pointer]
    if isinstance(target, dict):
        for k in sorted(set(exported) | set(target)):
            if k not in exported or k not in target:
                found.append(child(pointer, k))
            else:
                found += differences(exported[k], target[k], child(pointer, k), widened)
        return found
    if isinstance(target, list):
        if len(exported) != len(target):
            return [pointer]
        for i, (x, y) in enumerate(zip(exported, target)):
            found += differences(x, y, child(pointer, i), widened)
        return found
    return [] if exported == target else [pointer]


JSON_KINDS = {"string", "number", "integer", "boolean", "null", "array", "object"}


def kind_of(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def layer(report, name):
    return next((l["state"] for l in report.get("layers", []) if l["layer"] == name), None)


def layers(report):
    return {l["layer"]: l["state"] for l in report.get("layers", [])}


def diagnostics(report, name):
    return next((l.get("diagnostics", []) for l in report.get("layers", []) if l["layer"] == name), [])


def escape(token):
    return str(token).replace("~", "~0").replace("/", "~1")


def child(pointer, token):
    return f"{pointer}/{escape(token)}"


def number_text(x):
    """A double as JSON writes it: Python's shortest round trip (`0.05`, `720.0`, `1e-05`)."""
    return repr(float(x))


class Study:
    def __init__(self, root, mantra, scratch):
        self.root = root
        self.mantra = mantra
        self.scratch = scratch
        self.current = None

    # ---- running ------------------------------------------------------------------------------
    def placeholder(self, text):
        return text.replace(str(self.scratch), "$SCRATCH").replace(str(self.root) + "/", "")

    @staticmethod
    def quote(text):
        if text == "" or any(c in text for c in " ()*^+\"'[]{};$&|<>~`"):
            return "'" + text.replace("'", "'\\''") + "'"
        return text

    def shown(self, args):
        return "mantra " + " ".join(self.quote(self.placeholder(str(a))) for a in args)

    def raw(self, *args, stdin=None):
        command = [str(self.mantra), *[str(a) for a in args]]
        return subprocess.run(command, cwd=self.root, capture_output=True, text=True, input=stdin)

    def run(self, *args, record=True, allow_exit_1=False):
        done = self.raw(*args)
        if record and self.current is not None:
            self.current["commands"].append(self.shown(args))
        if done.returncode != 0 and not (allow_exit_1 and done.returncode == 1):
            raise Failure(f"`{self.shown(args)}` failed:\n{done.stderr}")
        out = done.stdout.strip()
        return json.loads(out) if out.startswith(("{", "[")) else out

    def refused(self, *args):
        done = self.raw(*args)
        if done.returncode == 0:
            raise Failure(f"`{self.shown(args)}` was expected to be refused and was not")
        return self.placeholder(done.stderr.strip())

    def claim(self, text, holds, **evidence):
        self.current["claims"].append({"claim": text, "holds": bool(holds), "evidence": evidence})
        if not holds:
            raise Failure(f"{self.current['name']}: {text}: {json.dumps(evidence, default=str)}")

    # ---- the generic walk ---------------------------------------------------------------------
    def view(self, key, pointer, choices):
        args = ["document", "show", "--schema", key, "--at", pointer, "--depth", "1", "--format", "json"]
        for at, alternative in choices.items():
            args += ["--choose", f"{at}={alternative}"]
        return self.run(*args, record=False)["node"]

    def choice_for(self, node, value):
        """The alternative of the union at `node` the target's value is, from the schema's tag."""
        alternatives = node["alternatives"]
        labels = [o["label"] for o in alternatives["options"]]
        if value is None and "null" in labels:
            return "null"
        tag = alternatives.get("tag")
        if tag and isinstance(value, dict) and value.get(tag) in labels:
            return value[tag]
        if isinstance(value, dict) and len(value) == 1 and next(iter(value)) in labels:
            return next(iter(value))
        # An untagged union of a JSON kind beside a named type: the value's kind decides.
        kind = kind_of(value)
        fitting = [label for label in labels if label == kind
                   or (label not in JSON_KINDS and kind in ("object", "array"))]
        if len(fitting) == 1:
            return fitting[0]
        raise Failure(f"no alternative of {labels} names the value at {node['pointer']}: {value!r}")

    def literal(self, value):
        if value is None:
            return ["--null"]
        if isinstance(value, bool):
            return ["--boolean", "true" if value else "false"]
        if isinstance(value, int):
            return ["--integer", str(value)]
        if isinstance(value, float):
            return ["--number", number_text(value)]
        if isinstance(value, str):
            return ["--string", value]
        raise Failure(f"not a scalar: {value!r}")

    def write(self, draft, key, pointer, value, choices, fixed=()):
        """The commands that write `value` at `pointer`, with the unions on the way chosen."""
        node = self.view(key, pointer, choices)
        if node.get("type") == "choice" and not isinstance(value, (dict, list)) and value is not None:
            # A union of scalars (a string enum beside a constant) is settled by the value.
            self.run("document", "set", draft, pointer, *self.literal(value))
            return choices
        if node.get("type") == "any" and isinstance(value, (dict, list)):
            # Where the schema declares nothing (a theme patch), the container is said first.
            self.run("document", "set", draft, pointer, "--object" if isinstance(value, dict) else "--array")
            if isinstance(value, dict):
                for name, item in value.items():
                    choices = self.write(draft, key, child(pointer, name), item, choices)
            else:
                for item in value:
                    if isinstance(item, (dict, list)):
                        raise Failure(f"a nested container in an undeclared array at {pointer}")
                    self.run("document", "insert", draft, child(pointer, "-"), *self.literal(item))
            return choices
        if node.get("type") == "choice":
            alternative = self.choice_for(node, value)
            self.run("document", "choose", draft, pointer, alternative)
            choices = {**choices, pointer: alternative}
            if value is None:
                return choices
            tag = node["alternatives"].get("tag")
            self.tags[pointer] = tag
            fixed = (tag,) if tag else ()
            if isinstance(value, dict) and len(value) == 1 and next(iter(value)) == alternative \
                    and not tag:
                return self.write(draft, key, child(pointer, alternative), value[alternative], choices)
            node = self.view(key, pointer, choices)
            chosen = True
        else:
            chosen = False
        if isinstance(value, dict):
            fields = [(k, v) for k, v in value.items() if k not in fixed and k != "schema_version"]
            if not fields and pointer and not chosen:
                self.run("document", "set", draft, pointer, "--object")
            for name, item in fields:
                choices = self.write(draft, key, child(pointer, name), item, choices)
            return choices
        if isinstance(value, list):
            if not value:
                self.run("document", "set", draft, pointer, "--array")
                return choices
            for index, item in enumerate(value):
                here = child(pointer, index)
                if isinstance(item, (dict, list)):
                    item_node = self.view(key, child(pointer, "-"), choices)
                    if item_node.get("type") == "choice":
                        alternative = self.choice_for(item_node, item)
                        self.run("document", "choose", draft, child(pointer, "-"), alternative)
                        choices = {**choices, here: alternative}
                        tag = item_node["alternatives"].get("tag")
                        self.tags[here] = tag
                        rest = {k: v for k, v in item.items() if k != tag} if isinstance(item, dict) else item
                        for name, field in (rest.items() if isinstance(rest, dict) else []):
                            choices = self.write(draft, key, child(here, name), field, choices)
                        continue
                    self.run("document", "insert", draft, child(pointer, "-"),
                             "--object" if isinstance(item, dict) else "--array")
                    if isinstance(item, dict):
                        for name, field in item.items():
                            choices = self.write(draft, key, child(here, name), field, choices)
                    else:
                        for element in item:
                            choices = self.write(draft, key, child(here, "-"), element, choices)
                else:
                    self.run("document", "insert", draft, child(pointer, "-"), *self.literal(item))
            return choices
        self.run("document", "set", draft, pointer, *self.literal(value))
        return choices

    def build(self, name, key, target):
        """A workflow: `new`, the walk, `status`, `export`; the export held to the target."""
        self.current = {"name": name, "key": key, "target": target, "commands": [], "claims": []}
        draft = self.scratch / f"{name}.draft.json"
        out = self.scratch / f"{name}.json"
        self.run("document", "new", "--schema", key, "--draft", draft)
        document = json.loads((self.root / target).read_text())
        # A schema that admits several versions (a request that reads its earlier ones, #422)
        # leaves the version to the author: `new` writes none, so the target's is set.
        if "schema_version" not in json.loads(draft.read_text())["instance"] \
                and "schema_version" in document:
            self.run("document", "set", draft, "/schema_version", "--string", document["schema_version"])
            self.author_versions = getattr(self, "author_versions", set()) | {name}
        self.tags = {}
        self.current["choices"] = self.write(draft, key, "", document, {})
        self.current["tags"] = self.tags
        status = self.run("document", "status", draft, allow_exit_1=True)
        self.claim("the draft is complete", status["complete"],
                   missing=status.get("missing"), unresolved=status.get("unresolved"))
        report = self.run("document", "export", draft, "--output", out)
        exported = json.loads(out.read_text())
        widened = []
        found = differences(exported, document, widened=widened)
        self.claim("the export is the committed document, value for value and kind for kind",
                   not found, differences=found)
        self.current["widened"] = widened
        self.current["edits"] = sum(1 for c in self.current["commands"]
                                    if c.split()[2] in ("set", "choose", "insert"))
        self.current["sha256"] = report["result_digest"] if "result_digest" in report else \
            hashlib.sha256(out.read_bytes()).hexdigest()
        return draft, out

    # ---- consumers ----------------------------------------------------------------------------
    def consumers(self, built):
        """Each export passed to the command that reads it; the run is recorded with the workflow."""
        sc = self.scratch
        fx = "validation/vpc/fixtures"

        def consume(name, *args):
            entry = next(w for w in self.workflows if w["name"] == name)
            self.current = entry
            self.run(*args)
            entry["consumer"] = self.shown(args)

        consume("binding", "bind-data", BINDING_CSV, "--binding", built["binding"],
                "--output", sc / "bound.events.json")
        golden_sim = sc / "golden.simulation.json"
        self.run("simulate", VPC_MODEL, VPC_EVENTS, "--fit", VPC_FIT, "--replicates", "20", "--seed", "87",
                 "--output", golden_sim, record=False)
        for name in ("vpc", "vpc-binless"):
            consume(name, "vpc", VPC_MODEL, VPC_EVENTS, "--fit", VPC_FIT, "--simulation", golden_sim,
                    "--request", built[name], "--output", sc / f"{name}.summary.json")
        sims = {}
        for label, model, events in (
                ("counts", "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json",
                 f"{fx}/counts.events.json"),
                ("events", "validation/tte/fixtures/weibull_ph_right_censored.model.json",
                 f"{fx}/event_times.events.json"),
                ("derived", f"{fx}/derived_endpoints.model.json", f"{fx}/derived_endpoints.events.json")):
            sims[label] = (model, events, sc / f"{label}.simulation.json")
            self.run("simulate", model, events, "--replicates", "20", "--seed", "87",
                     "--output", sims[label][2], record=False)
        for name, label in (("vpc-categorical", "counts"), ("vpc-survival", "events"), ("vpc-derived", "derived")):
            model, events, sim = sims[label]
            consume(name, "vpc", model, events, "--simulation", sim, "--request", built[name],
                    "--output", sc / f"{name}.summary.json")
        consume("figure", "plot", "render", built["figure"], "--format", "svg", "--output", sc / "figure.svg")
        consume("theme", "plot", "render", built["figure"], "--theme", built["theme"], "--format", "svg",
                "--output", sc / "figure-themed.svg")
        project = sc / "project"
        self.run("project", "init", project, "--name", "document-authoring", record=False)
        fit = self.run("project", "record-attempt", "--project", project, "--bundle", VPC_FIT, "--name", "fit",
                       record=False)
        self.run("project", "set-ref", "--project", project, "fit-analysis", fit["analysis_id"], record=False)
        for ref in ("sim", "sim-threads4"):
            bundle = sc / f"bundle-{ref}"
            self.run("simulate", VPC_MODEL, VPC_EVENTS, "--fit", VPC_FIT, "--replicates", "20", "--seed", "87",
                     "--bundle", bundle, record=False)
            self.run("project", "record-attempt", "--project", project, "--bundle", bundle, "--name", ref,
                     record=False)
        self.run("project", "add-theme", "--project", project, "--base", "light",
                 "--patch", "validation/plotting/fixtures/themes/compact.json", "--name", "house", record=False)
        consume("plotset", "project", "validate-plotset", "--project", project, built["plotset"])
        self.current = next(w for w in self.workflows if w["name"] == "plotset")
        checked = self.run("document", "check", "--file", built["plotset"], "--context", f"project={project}")
        self.claim("the plotset's context layer runs against the project and passes",
                   layer(checked, "context") == "passed", layers=layers(checked))
        mie = "validation/mie_bioequivalence/fixtures"
        consume("generality", "mie-be", f"{mie}/analysis.model.json", f"{mie}/study_n24_rich.events.json",
                built["generality"], "--fit", f"{mie}/study_n24_rich.fit.json",
                "--scenario", f"{mie}/scenario.events.json", "--output", sc / "mie.json")
        self.current = None
        return project

    # ---- refusals -----------------------------------------------------------------------------
    def refusals(self, built, project):
        """What the issue says must be refused, each with its pointer and repair, writing nothing."""
        rows = []
        sc = self.scratch

        def refuse(what, draft, *args, expect=(), absent=()):
            before = draft.read_bytes() if draft is not None and draft.exists() else None
            message = self.refused(*args)
            after = draft.read_bytes() if draft is not None and draft.exists() else None
            holds = before == after and all(e in message for e in expect) \
                and not any(a in message for a in absent)
            rows.append({"refusal": what, "command": self.shown(args), "message": message,
                         "names": list(expect), "wrote_nothing": before == after, "holds": holds})
            if not holds:
                raise Failure(f"refusal {what!r}: {message}")

        draft = sc / "refusals.draft.json"
        self.run("document", "new", "--schema", "vpc-request", "--draft", draft, record=False)
        self.run("document", "choose", draft, "/binning", "binless", record=False)
        self.run("document", "set", draft, "/binning/grid_points", "--integer", "49", record=False)
        refuse("a number given as a string", draft, "document", "set", draft, "/interval", "--string", "0.9",
               expect=("/interval", "--number"))
        refuse("a fraction where the field is an integer", draft, "document", "set", draft, "/minimum_records",
               "--number", "5.5", expect=("/minimum_records",))
        refuse("an integer beyond 64 bits", draft, "document", "set", draft, "/minimum_records",
               "--integer", "18446744073709551616", expect=("64 bits",))
        refuse("a number JSON does not write", draft, "document", "set", draft, "/interval", "--number", ".9",
               expect=("not a JSON number",))
        refuse("a field the contract does not have", draft, "document", "set", draft, "/intervals",
               "--number", "0.9", expect=("/intervals", "interval"))
        refuse("a value outside the listed ones", draft, "document", "set", draft, "/quantile_type",
               "--string", "type10", expect=("/quantile_type", "type7"))
        refuse("an alternative switched with values that would be lost", draft, "document", "choose", draft,
               "/binning", "edges", expect=("/binning/grid_points", "--discard"),
               # The tag is rewritten to the new alternative's, never counted as dropped.
               absent=("/binning/kind",))
        refuse("an edit against a stale digest", draft, "document", "set", draft, "/interval", "--number", "0.9",
               "--expect-digest", "0" * 64, expect=("digest",))
        refuse("an export of an incomplete draft", draft, "document", "export", draft,
               "--output", sc / "never.json", expect=("not written", "schema_required"))
        refuse("an export over an existing file", None, "document", "export", built["vpc-draft"],
               "--output", built["vpc"], expect=("--force",))
        refuse("a guided build with no terminal", None, "document", "build", "--schema", "vpc-request",
               "--interactive", "--output", sc / "never.json", expect=("document prompt",))
        refuse("a model package built here", None, "document", "new", "--schema", "model-package",
               "--draft", sc / "never.draft.json", expect=("mantra model",))
        refuse("a report built here", None, "document", "new", "--schema", "vpc-summary",
               "--draft", sc / "never.draft.json", expect=("not built by hand", "a command writes it"))
        stage = sc / "stage.json"
        stage.write_bytes((json.dumps({"schema_version": "mantra.composition-stage/v1alpha1"}) + "\n").encode())
        refuse("a version two contracts share, with no key", None, "document", "check", "--file", stage,
               expect=("composition-stage", "composition-stage-record", "--schema"))
        for path in (sc / "never.json", sc / "never.draft.json"):
            if path.exists():
                raise Failure(f"a refusal wrote {path}")
        # The binding's context layer: the owner's binder over the data, nothing written.
        rows += self.binding_context(built["binding"])
        return rows

    def binding_context(self, binding):
        rows = []
        source = (self.root / BINDING_CSV).read_text().splitlines()
        header, records = source[0], source[1:]
        cols = header.split(",")

        def variant(name, edit, expect):
            rows_out = [r.split(",") for r in records]
            edit(rows_out)
            path = self.scratch / f"{name}.csv"
            path.write_bytes(("\n".join([header] + [",".join(r) for r in rows_out]) + "\n").encode())
            done = self.raw("document", "check", "--file", binding, "--context", f"data={path}")
            report = json.loads(done.stdout) if done.stdout.strip().startswith("{") else {}
            found = diagnostics(report, "context")
            text = json.dumps(found)
            holds = done.returncode == 1 and layer(report, "context") == "failed" and \
                all(e in text for e in expect) and layer(report, "standalone") == "passed"
            rows.append({"refusal": f"binding context: {name}", "command": self.shown(
                ["document", "check", "--file", binding, "--context", f"data={path}"]),
                "message": self.placeholder("; ".join(d["message"] for d in found)), "names": list(expect),
                "wrote_nothing": True, "holds": holds})
            if not holds:
                raise Failure(f"binding context {name}: {done.stderr or text}")

        i_time, i_evid, i_order, i_mdv, i_dv = (cols.index(c) for c in ("TIME", "EVID", "ORDER", "MDV", "DV"))

        def simultaneous(rows_):
            # A second dose at an observation's time, with no order column to rank them.
            first_obs = next(r for r in rows_ if r[i_evid] == "0")
            dose = list(next(r for r in rows_ if r[i_evid] == "1"))
            dose[i_time] = first_obs[i_time]
            dose[i_order] = ""
            rows_.insert(rows_.index(first_obs), dose)

        def contradictory(rows_):
            # An observation marked missing (MDV 1) that carries a value.
            obs = next(r for r in rows_ if r[i_evid] == "0" and r[i_dv])
            obs[i_mdv] = "1"

        variant("ambiguous simultaneous events", simultaneous, ("ambiguous",))
        variant("contradictory observation state", contradictory, ("MDV",))
        return rows

    # ---- guided entry -------------------------------------------------------------------------
    GUIDED_ANSWERS = ["1", "binless", "kernel_quantile", "silverman", "49", "0.05", "0.5", "0.95", ":done",
                      "type7", "0.9", "none", "5",
                      "dosing and sampling as recorded; no dropout; no adaptive dosing",
                      "keep_in_denominator", ":include /simulated_lloq", "0.05", ":done"]

    def guided(self, built):
        """The binless request answered in plain words, one `document prompt` per answer."""
        self.current = {"name": "guided", "key": "vpc-request", "commands": [], "claims": [], "questions": []}
        draft = self.scratch / "guided.draft.json"
        out = self.scratch / "guided.json"
        self.run("document", "new", "--schema", "vpc-request", "--draft", draft)
        step = self.run("document", "prompt", draft)
        for answer in self.GUIDED_ANSWERS:
            asked = step.get("question") or {}
            self.current["questions"].append({"pointer": asked.get("pointer"), "kind": asked.get("kind"),
                                              "answer": answer, "state": step["state"]})
            step = self.run("document", "prompt", draft, "--answer", answer)
        self.claim("the session ends on :done with nothing left to ask", step["reply"]["outcome"] == "done",
                   outcome=step["reply"]["outcome"])
        self.run("document", "export", draft, "--output", out)
        self.claim("the guided export is the typed build's export byte for byte",
                   out.read_bytes() == built["vpc-binless"].read_bytes())
        self.claim("no answer was JSON", not any(a.lstrip().startswith(("{", "[", '"')) for a in self.GUIDED_ANSWERS))
        return self.current

    # ---- R ------------------------------------------------------------------------------------
    def r_value(self, value, pointer, choices, tags, root=False, keep_version=False):
        """The R expression a user writes for `value` (issue #384's value rules)."""
        if pointer in choices and not root:
            alternative = choices[pointer]
            if alternative == "null":
                return "mantra_null()"
            # The tag is the alternative itself, so it is not written again.
            tag = tags.get(pointer)
            fields = value if isinstance(value, dict) else {}
            inner = [f"{r_name(k)} = {self.r_value(v, child(pointer, k), choices, tags)}"
                     for k, v in fields.items() if k != tag]
            return f"mantra_choice({r_string(alternative)}{''.join(', ' + i for i in inner)})"
        if value is None:
            return "mantra_null()"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, int):
            return f"{value}L" if abs(value) < 2 ** 31 else f'mantra_integer("{value}")'
        if isinstance(value, float):
            return number_text(value)
        if isinstance(value, str):
            return r_string(value)
        if isinstance(value, list):
            return "mantra_array(" + ", ".join(self.r_value(v, child(pointer, i), choices, tags)
                                               for i, v in enumerate(value)) + ")"
        fields = [(k, v) for k, v in value.items()
                  if not (root and k == "schema_version" and not keep_version)]
        if not fields:
            return "mantra_object()"
        return "list(" + ", ".join(f"{r_name(k)} = {self.r_value(v, child(pointer, k), choices, tags)}"
                                   for k, v in fields) + ")"

    def r_part(self, built, plans):
        """Each workflow built from R values; its export the CLI's byte for byte."""
        lines = ["library(mantra)", "args <- commandArgs(trailingOnly = TRUE)", "scratch <- args[[1]]"]
        for name, key, _ in WORKFLOWS:
            document, choices, tags = plans[name]
            lines += [
                f"# {name}: {key}",
                f'd <- mantra_document_new({r_string(key)}, file.path(scratch, "{name}.r.draft.json"))',
                f"d <- mantra_document_fill(d, {self.r_value(document, '', choices, tags, root=True, keep_version=name in getattr(self, 'author_versions', set()))})",
                f'invisible(mantra_document_export(d, file.path(scratch, "{name}.r.json")))',
            ]
        script = self.scratch / "build.R"
        script.write_bytes(("\n".join(lines) + "\n").encode())
        done = subprocess.run(["Rscript", str(script), str(self.scratch)], cwd=self.root,
                              capture_output=True, text=True)
        rows = []
        for name, key, _ in WORKFLOWS:
            r_out = self.scratch / f"{name}.r.json"
            identical = r_out.exists() and r_out.read_bytes() == built[name].read_bytes()
            rows.append({"name": name, "key": key, "identical": identical})
        transcript = [self.placeholder(line) for line in lines]
        if done.returncode != 0 or not all(r["identical"] for r in rows):
            raise Failure(f"R: {done.stderr[-2000:]} {rows}")
        return {"script": transcript, "workflows": rows}

    # ---- samples ------------------------------------------------------------------------------
    def samples(self, built):
        """One of each `mantra document` output, for the schema check to validate
        (`mantra schema --check`), paths written by their placeholders."""
        sc = self.scratch
        draft = sc / "sample.draft.json"
        self.run("document", "new", "--schema", "vpc-request", "--draft", draft, record=False)
        outputs = {
            "catalog": self.run("document", "schemas", "--role", "input", "--format", "json", record=False),
            "view_schema": self.run("document", "show", "--schema", "vpc-request", "--at", "/binning",
                                    "--format", "json", record=False),
            "view_file": self.run("document", "show", "--file", built["vpc-binless"], "--format", "json",
                                  record=False),
            "check": self.run("document", "check", "--file", built["binding"], "--context",
                              f"data={BINDING_CSV}", record=False),
            "edit": self.run("document", "choose", draft, "/binning", "binless", record=False),
            "status": self.run("document", "status", draft, allow_exit_1=True, record=False),
            "prompt": self.run("document", "prompt", draft, "--answer", "kernel_quantile", record=False),
            "export": self.run("document", "export", built["vpc-binless-draft"], "--output", sc / "sample.json",
                               record=False),
            "draft": json.loads(built["vpc-binless-draft"].read_text()),
        }
        folder = self.root / "validation/document_authoring/reports/samples"
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in outputs.items():
            text = self.placeholder(json.dumps(value, indent=2, ensure_ascii=False)) + "\n"
            (folder / f"{name}.json").write_bytes(text.encode())
        return sorted(outputs)

    # ---- coverage -----------------------------------------------------------------------------
    def coverage(self):
        listing = self.run("document", "schemas", "--format", "json", record=False)
        entries = []
        for e in listing["entries"]:
            entries.append({
                "key": e["key"], "role": e["role"], "authoring": e["authoring"]["kind"],
                "reason": e["authoring"].get("reason") or e["authoring"].get("command"),
                "layers": [k for k in ("typed", "owner_reader", "standalone", "context", "migrate") if e["layers"][k]],
                "context": [c["name"] for c in e.get("context", [])],
                "consumers": [f"{c['command']} --{c['argument'].replace('_', '-')}" for c in e.get("consumers", [])],
                "fields": e["fields"], "described_fields": e["described_fields"],
            })
        return {"entries": entries, "shared_versions": listing["shared_versions"],
                "vocabulary": listing["vocabulary"]}


def r_string(text):
    return json.dumps(text, ensure_ascii=False)


def r_name(name):
    if name.replace("_", "a").isalnum() and not name[0].isdigit() and not name.startswith("_"):
        return name
    return "`" + name.replace("`", "\\`") + "`"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default=None)
    parser.add_argument("--no-r", action="store_true", help="skip the R part (for a quick look; not committed)")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    mantra = pathlib.Path(args.mantra) if args.mantra else root / "target" / "release" / "mantra"
    if not mantra.exists():
        print(f"document_authoring: no binary at {mantra}; run `cargo build --release -p mantra-cli`",
              file=sys.stderr)
        return 1
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mantra-document-authoring-"))
    try:
        study = Study(root, mantra, scratch)
        study.workflows = []
        built, plans = {}, {}
        for name, key, target in WORKFLOWS:
            draft, out = study.build(name, key, target)
            study.workflows.append(study.current)
            built[name], built[f"{name}-draft"] = out, draft
            plans[name] = (json.loads((root / target).read_text()), study.current.pop("choices"),
                           study.current.pop("tags"))
        project = study.consumers(built)
        refusals = study.refusals(built, project)
        guided = study.guided(built)
        r = None if args.no_r else study.r_part(built, plans)
        coverage = study.coverage()
        samples = None if args.no_r else study.samples(built)
        claims = [c for w in study.workflows for c in w["claims"]] + guided["claims"]
        report = {
            "schema_version": SCHEMA,
            "usability_study": "not run (owner decision on issue #384); the transcripts are the evidence",
            "workflows": study.workflows,
            "guided": guided,
            "refusals": refusals,
            "r": r,
            "coverage": coverage,
            "samples": samples,
            "claims_total": len(claims) + len(refusals) + (len(r["workflows"]) if r else 0),
            "claims_failed": sum(1 for c in claims if not c["holds"]) + sum(1 for x in refusals if not x["holds"]),
        }
        if args.no_r:
            print("document_authoring: --no-r: the report is not written")
            return 0
        out = root / REPORT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
        print(f"document_authoring: {len(study.workflows)} documents rebuilt, {report['claims_total']} claims, "
              f"{report['claims_failed']} failed")
        return 1 if report["claims_failed"] else 0
    except Failure as failure:
        print(f"document_authoring: {failure}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
