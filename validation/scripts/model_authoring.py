#!/usr/bin/env python3
"""The `mantra model` command surface (issue #59): committed fixtures rebuilt from nothing.

Each fixture is rebuilt by `mantra model` commands alone, starting from `mantra model new` with no
template: one `add-parameter` per population parameter, `add-effect` and `set-covariance` per block,
`add-individual` with the expression written as text, `add-component` from the component's fields
(a `generic_ode` as `--state` and `--derivative STATE=TEXT`), `add-endpoint` per endpoint. The text
typed for every expression is what `mantra model show --format json` prints for the fixture, so the
transcript is also the printer's output read back. The claims, checked here and failing the run:
the rebuilt model compiles; its semantic hash is the committed fixture's; `show` of the rebuilt model
is `show` of the fixture byte for byte; and setting every individual parameter's expression to its
own printed text is refused as a no-op (the only way that holds is an exact re-parse). The report
names paths by a placeholder so two runs write the same bytes.

    model_authoring.py ROOT [--mantra PATH]

Issue #336 adds a second part, `ux` in the same report: each fixture rebuilt with the macros
(`add-structural`, `--new-residual`) beside the granular build, held to the same package and
counted in edits; the exit contract (an applied edit is not a ready model); the five mistakes the
issue names, each with its path, found value, allowed choices and repair; a batch previewed and
committed under the preview's digest; and the intent review with and without events. Two reviews
are written as samples the schema check validates.

Needs the release binary (`cargo build --release -p mantra-cli`).
"""

import argparse
import hashlib
import json
import re
import pathlib
import shutil
import subprocess
import sys
import tempfile

SCHEMA = "mantra.model-authoring-report/v1alpha1"
REPORT = "validation/model_authoring/reports/model_authoring.json"
FIXTURES = [
    "fixtures/one_compartment_oral.model.json",
    "validation/basic/fixtures/simple_covariate.model.json",
    "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json",
]


class Failure(Exception):
    pass


class Study:
    def __init__(self, root, mantra, scratch):
        self.root = root
        self.mantra = mantra
        self.scratch = scratch
        self.fixtures = []
        self.current = None

    def raw(self, *args):
        """Runs a command outside any transcript and returns the finished process."""
        command = [str(self.mantra), *[str(a) for a in args]]
        return subprocess.run(command, cwd=self.root, capture_output=True, text=True)

    def run(self, *args, expect_failure=False, text=False):
        command = [str(self.mantra), *[str(a) for a in args]]
        done = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        shown = " ".join(self.quote(self.placeholder(str(a))) for a in args)
        if self.current is not None and not expect_failure:
            self.current["commands"].append(f"mantra {shown}")
        if expect_failure:
            if done.returncode == 0:
                raise Failure(f"`mantra {shown}` was expected to be refused and was not")
            return done.stderr.strip()
        if done.returncode != 0:
            raise Failure(f"`mantra {shown}` failed:\n{done.stderr}")
        out = done.stdout.strip()
        if text:
            return out
        return json.loads(out) if out.startswith(("{", "[")) else out

    @staticmethod
    def quote(text):
        if text == "" or any(c in text for c in " ()*^/+\"'[]{}"):
            return "'" + text.replace("'", "'\\''") + "'"
        return text

    def placeholder(self, text):
        return text.replace(str(self.scratch), "$SCRATCH").replace(str(self.root) + "/", "")

    def claim(self, text, holds, **evidence):
        self.current["claims"].append({"claim": text, "holds": bool(holds), "evidence": evidence})
        if not holds:
            raise Failure(f"{self.current['fixture']}: {text}: {json.dumps(evidence, default=str)}")

    # ---- the rebuild -------------------------------------------------------------------------
    def rebuild(self, fixture):
        self.current = {"fixture": fixture, "commands": [], "claims": []}
        self.fixtures.append(self.current)
        source = self.root / fixture
        package = json.loads(source.read_text())
        model = package["scientific_model"]
        shown = self.run("model", "show", source, "--format", "json")
        texts = shown["text"]
        target = self.scratch / (pathlib.Path(fixture).name.replace(".model.json", "") + ".rebuilt.model.json")
        if target.exists():
            target.unlink()
        self.run("model", "new", target, "--id", model["id"])
        for p in model["parameters"]:
            self.run("model", "add-parameter", target, p["id"], number(p["value"]), "--unit", p["unit"]["symbol"],
                     "--domain", domain_text(p["domain"]), "--role", p["role"])
        for block in model["random_effects"]:
            effects = block["effects"]
            cov = block["covariance"]
            for i, effect in enumerate(effects):
                self.run("model", "add-effect", target, effect, "--block", block["id"], "--variance", number(cov[i][i]))
            for i in range(len(effects)):
                for j in range(i):
                    if cov[i][j] != 0.0:
                        self.run("model", "set-covariance", target, effects[j], effects[i], number(cov[i][j]))
        # A covariate the fixture reads but never declares resolves bare in the fixture (an
        # expression of the model reads it); a model built from nothing has not read it yet, so
        # its first reading is written `covariate(WT)` — after that, bare `WT` resolves.
        first_reading = read_covariates(model) - declared_covariates(model)
        for index, individual in enumerate(model["individual_parameters"]):
            text = texts[f"/individual_parameters/{index}/expression"]
            typed = explicit_covariates(text, first_reading)
            self.run("model", "add-individual", target, individual["id"], "--unit", individual["unit"]["symbol"],
                     "--expression", typed)
            first_reading -= {name for name in first_reading if re.search(rf"\b{re.escape(name)}\b", text)}
        for component in model["components"]:
            args = ["model", "add-component", target, component["kind"], component["id"]]
            for key, value in component.items():
                if key in ("kind", "id", "compartments", "derivatives"):
                    continue
                args += ["--set", f"{key}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}"]
            for state in component.get("compartments", []):
                args += ["--state", state]
            for index, state in enumerate(component.get("compartments", [])):
                if "derivatives" in component:
                    args += ["--derivative", f"{state}={texts[f'/components/0/derivatives/{index}']}"]
            self.run(*args)
        for endpoint in model["endpoints"]:
            prediction = endpoint["prediction"]
            if isinstance(prediction, dict):
                (key, inner), = prediction.items()
                prediction = f"{key}={inner['id']}"
            likelihood = endpoint["likelihood"]
            args = ["model", "add-endpoint", target, endpoint["id"], "--component", endpoint["component"],
                    "--prediction", prediction, "--likelihood", likelihood["kind"]]
            for key, value in likelihood.items():
                if key != "kind":
                    args += ["--residual", f"{key}={value}"]
            if "unit" in endpoint:
                args += ["--unit", endpoint["unit"]["symbol"]]
            report = self.run(*args)
        check = self.run("model", "check", target)
        self.claim("the rebuilt model compiles", check["compiles"], compile_error=check.get("compile_error"))
        committed = self.run("inspect-model", source)["semantic_hash"]
        self.claim("its semantic hash is the committed fixture's", check["semantic_hash"] == committed,
                   rebuilt=check["semantic_hash"], committed=committed)
        self.claim("the last edit's report carries the same hash", report["semantic_hash"] == committed)
        rebuilt_text = self.run("model", "show", target, text=True)
        fixture_text = self.run("model", "show", source, text=True)
        self.claim("`show` of the rebuilt model is `show` of the fixture", rebuilt_text == fixture_text,
                   lines=len(fixture_text.splitlines()))
        noops = 0
        for index, individual in enumerate(model["individual_parameters"]):
            text = texts[f"/individual_parameters/{index}/expression"]
            message = self.run("model", "set-expression", target, individual["id"], "--expression", text,
                               expect_failure=True)
            if "change nothing" not in message:
                raise Failure(f"{individual['id']}: `{text}` did not re-parse to itself: {message}")
            noops += 1
        self.claim("every individual parameter's printed expression re-parses to exactly itself (a no-op edit)",
                   noops == len(model["individual_parameters"]), expressions=noops)
        self.current["show"] = rebuilt_text
        self.current["semantic_hash"] = committed
        self.current["commands_count"] = len(self.current["commands"])
        self.current["edits"] = sum(1 for c in self.current["commands"] if is_edit(c))
        return target

    # ---- issue #336: the macros ----------------------------------------------------------------
    def macro_rebuild(self, fixture, granular):
        """The fixture rebuilt with the macros where a declaration is exactly one, and by the
        granular leaf elsewhere; every report's operations are replayed into a second file."""
        entry = {"fixture": fixture, "commands": [], "claims": []}
        self.current = entry
        source = self.root / fixture
        model = json.loads(source.read_text())["scientific_model"]
        texts = self.run("model", "show", source, "--format", "json")["text"]
        review = json.loads(self.raw("model", "review", source).stdout)
        entry["commands"].clear()
        stem = pathlib.Path(fixture).name.replace(".model.json", "")
        target = self.scratch / f"{stem}.macro.model.json"
        replay = self.scratch / f"{stem}.replay.model.json"
        for path in (target, replay):
            if path.exists():
                path.unlink()
        self.run("model", "new", target, "--id", model["id"])
        self.raw("model", "new", replay, "--id", model["id"])
        reports = []

        def edit(*args):
            report = self.run(*args)
            reports.append(report)
            done = self.raw("model", "apply", replay, "--op", json.dumps(report["operations"]))
            if done.returncode != 0:
                raise Failure(f"replaying {args[1]}'s operations failed: {done.stderr}")
            return report

        parameters = {p["id"]: p for p in model["parameters"]}
        block_of, variance_of = {}, {}
        for block in model["random_effects"]:
            for i, effect in enumerate(block["effects"]):
                block_of[effect] = block["id"]
                variance_of[effect] = block["covariance"][i][i]
        # A macro declares its parameter, effect and individual parameter at once, and the
        # semantic hash reads the order of all three lists: a declaration is written by the macro
        # only where that keeps the fixture's order (its individual parameter and its effect are
        # the next of their lists when its parameter's turn comes), and by its own leaf elsewhere.
        candidates = {}
        for individual in review["individual_parameters"]:
            if individual["mapping"] != "other" and len(individual["parameters"]) == 1:
                candidates.setdefault(individual["parameters"][0], individual)
        order = [i["id"] for i in model["individual_parameters"]]
        effect_order = [e for block in model["random_effects"] for e in block["effects"]]
        by_macro, next_individual, next_effect = {}, 0, 0
        for p in model["parameters"]:
            individual = candidates.get(p["id"])
            if individual is None or order.index(individual["id"]) != next_individual:
                continue
            effects = individual["random_effects"]
            if effects and effect_order.index(effects[0]) != next_effect:
                continue
            by_macro[p["id"]] = individual
            next_individual += 1
            next_effect += len(effects)
        # A parameter or effect a macro declares is not declared again; the rest keep their leaf.
        macro_effects = {e for i in by_macro.values() for e in i["random_effects"]}
        macro_individuals = {i["id"] for i in by_macro.values()}
        residual = [p for p in model["parameters"] if p["role"] == "residual"]
        for p in model["parameters"]:
            if p["role"] == "residual":
                continue
            individual = by_macro.get(p["id"])
            if individual is None:
                edit("model", "add-parameter", target, p["id"], number(p["value"]), "--unit", p["unit"]["symbol"],
                     "--domain", domain_text(p["domain"]), "--role", p["role"])
                continue
            args = ["model", "add-structural", target, p["id"], number(p["value"]), "--unit", p["unit"]["symbol"],
                    "--domain", domain_text(p["domain"]), "--individual", individual["id"],
                    "--mapping", individual["mapping"]]
            for effect in individual["random_effects"]:
                args += ["--effect", effect, "--block", block_of[effect], "--variance", number(variance_of[effect])]
            edit(*args)
        for block in model["random_effects"]:
            effects, cov = block["effects"], block["covariance"]
            for i, effect in enumerate(effects):
                if effect not in macro_effects:
                    edit("model", "add-effect", target, effect, "--block", block["id"], "--variance", number(cov[i][i]))
            for i in range(len(effects)):
                for j in range(i):
                    if cov[i][j] != 0.0:
                        edit("model", "set-covariance", target, effects[j], effects[i], number(cov[i][j]))
        first_reading = read_covariates(model) - declared_covariates(model)
        for index, individual in enumerate(model["individual_parameters"]):
            if individual["id"] in macro_individuals:
                continue
            text = texts[f"/individual_parameters/{index}/expression"]
            edit("model", "add-individual", target, individual["id"], "--unit", individual["unit"]["symbol"],
                 "--expression", explicit_covariates(text, first_reading))
            first_reading -= {name for name in first_reading if re.search(rf"\b{re.escape(name)}\b", text)}
        for component in model["components"]:
            args = ["model", "add-component", target, component["kind"], component["id"]]
            for key, value in component.items():
                if key in ("kind", "id", "compartments", "derivatives"):
                    continue
                args += ["--set", f"{key}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}"]
            for state in component.get("compartments", []):
                args += ["--state", state]
            for index, state in enumerate(component.get("compartments", [])):
                if "derivatives" in component:
                    args += ["--derivative", f"{state}={texts[f'/components/0/derivatives/{index}']}"]
            edit(*args)
        declared = set()
        for endpoint in model["endpoints"]:
            prediction = endpoint["prediction"]
            if isinstance(prediction, dict):
                (key, inner), = prediction.items()
                prediction = f"{key}={inner['id']}"
            likelihood = endpoint["likelihood"]
            args = ["model", "add-endpoint", target, endpoint["id"], "--component", endpoint["component"],
                    "--prediction", prediction, "--likelihood", likelihood["kind"]]
            for key, value in likelihood.items():
                if key == "kind":
                    continue
                p = parameters[value]
                args += ["--new-residual",
                         f"{key}={value}={number(p['value'])}:{p['unit']['symbol']}:{domain_text(p['domain'])}"]
                declared.add(value)
            if "unit" in endpoint:
                args += ["--unit", endpoint["unit"]["symbol"]]
            edit(*args)
        if declared != {p["id"] for p in residual}:
            raise Failure(f"{fixture}: residual parameters {sorted(declared)} are not the fixture's")
        last = reports[-1]
        committed = self.raw("inspect-model", source)
        committed = json.loads(committed.stdout)["semantic_hash"]
        self.claim("the macro build compiles and is ready", last["compiles"] and last["status"]["ready"],
                   compile_error=last.get("compile_error"))
        self.claim("replaying every report's `operations` writes the same bytes as the macros did",
                   target.read_bytes() == replay.read_bytes(), result_digest=last["result_digest"],
                   replayed_digest=hashlib.sha256(replay.read_bytes()).hexdigest())
        self.claim("the report's `result_digest` is the SHA-256 of the file written",
                   last["result_digest"] == hashlib.sha256(target.read_bytes()).hexdigest())
        self.claim("its semantic hash is the committed fixture's and the granular build's",
                   last["semantic_hash"] == committed, macro=last["semantic_hash"], committed=committed)
        self.claim("`show` of the macro build is `show` of the granular build",
                   self.raw("model", "show", target).stdout == self.raw("model", "show", granular).stdout)
        entry["macro_edits"] = sum(1 for c in entry["commands"] if is_edit(c))
        entry["macros_used"] = sum(1 for r in reports if "macro" in r)
        self.current = None
        return entry

    # ---- issue #336: the contract, the errors, the batch, the review ---------------------------
    def contract(self):
        entry = {"claims": []}
        self.current = {"fixture": "exit contract", "commands": [], "claims": entry["claims"]}
        m = self.scratch / "contract.model.json"
        self.raw("model", "new", m, "--id", "draft")
        done = self.raw("model", "add-parameter", m, "CL", "4", "--unit", "L/h")
        report = json.loads(done.stdout)
        self.claim("an edit that applies exits 0 while its result does not compile",
                   done.returncode == 0 and report["compiles"] is False, exit=done.returncode)
        status = report["status"]
        self.claim("its report says the model is not ready and lists every missing declaration",
                   status["ready"] is False and [f["code"] for f in status["missing"]]
                   == ["no_component", "no_endpoint"],
                   missing=[f["code"] for f in status["missing"]],
                   next=[self.placeholder(n) for n in status["next"]])
        before = m.read_bytes()
        refused = self.raw("model", "add-parameter", m, "V", "20", "--unit", "L", "--require", "compiles")
        self.claim("`--require compiles` exits 1, prints no report and writes nothing",
                   refused.returncode == 1 and refused.stdout == "" and m.read_bytes() == before,
                   exit=refused.returncode, stderr_first_line=self.placeholder(refused.stderr.splitlines()[0]))
        check = self.raw("model", "check", m)
        self.claim("`check` exits 1 on the draft and `status` exits 0 with the same status",
                   check.returncode == 1 and self.raw("model", "status", m).returncode == 0
                   and json.loads(check.stdout)["status"] == json.loads(self.raw("model", "status", m).stdout)["status"])
        quiet = self.raw("model", "add-parameter", m, "V", "20", "--unit", "L")
        loud = self.raw("model", "add-parameter", m, "Ka", "1", "--unit", "1/h", "--summary")
        self.claim("`--summary` is on stderr alone; without it stderr is empty and stdout is one JSON document",
                   quiet.stderr == "" and "draft: does not compile" in loud.stderr
                   and isinstance(json.loads(loud.stdout), dict),
                   summary=[self.placeholder(line) for line in loud.stderr.splitlines()])
        self.current = None
        return entry

    def mistakes(self):
        """The five mistakes of the issue's acceptance, each as the tool reports it."""
        cases = []
        m = self.scratch / "mistakes.model.json"
        self.raw("model", "new", m, "--template", "one_compartment_oral")
        before = m.read_bytes()

        def refused(name, expect, *args):
            done = self.raw(*args)
            message = self.placeholder(done.stderr.strip())
            holds = done.returncode == 1 and done.stdout == "" and all(e in message for e in expect)
            cases.append({"mistake": name, "command": "mantra " + " ".join(self.quote(self.placeholder(str(a))) for a in args),
                          "outcome": "refused, exit 1, nothing written", "says": message, "holds": holds})
            if not holds:
                raise Failure(f"{name}: {message}")

        def reported(name, finding_of, expect, *args):
            done = self.raw(*args)
            finding = finding_of(json.loads(done.stdout))
            finding = json.loads(self.placeholder(json.dumps(finding)))
            holds = done.returncode == 0 and all(finding.get(k) == v for k, v in expect.items())
            cases.append({"mistake": name, "command": "mantra " + " ".join(self.quote(self.placeholder(str(a))) for a in args),
                          "outcome": "reported in `status`", "says": json.dumps(finding, ensure_ascii=False),
                          "holds": holds})
            if not holds:
                raise Failure(f"{name}: {finding}")

        refused("a missing field",
                ["scientific_model.components[id=PK].volume", "requires `volume`",
                 "mantra model explain component one_compartment_linear"],
                "model", "add-component", m, "one_compartment_linear", "PK", "--set", "clearance=CL_i")
        refused("an invalid enumeration word",
                ["scientific_model.components[id=PK].administration", 'found "oral"',
                 "allowed: iv_bolus, infusion, extravascular_first_order"],
                "model", "add-component", m, "one_compartment_linear", "PK", "--set", "clearance=CL_i",
                "--set", "volume=V_i", "--set", "administration=oral")
        refused("an undeclared identifier in an expression", ["column", "`ETA_CLX` is not declared"],
                "model", "set-expression", m, "CL_i", "--expression", "CL * exp(ETA_CLX)")
        reported("an undeclared identifier in a slot", lambda r: r["status"]["missing"][0],
                 {"code": "undeclared_individual", "path": "scientific_model.components[id=PK].clearance",
                  "found": "CLX_i", "allowed": ["CL_i", "Ka_i", "V_i"]},
                 "model", "add-component", m, "one_compartment_linear", "PK", "--set", "clearance=CLX_i",
                 "--set", "volume=V_i", "--set", "administration=iv_bolus", "--dry-run")
        reported("a unit mismatch", lambda r: r["status"]["invalid"][0],
                 {"code": "compiler", "path": "scientific_model.individual_parameters[id=CL_i]", "operation": 1},
                 "model", "apply", m, "--dry-run", "--op",
                 '[{"kind": "set_initial", "parameter": "V", "value": 21.0}, '
                 '{"kind": "set_parameter", "id": "CL", "unit": "L"}]')
        refused("a mutually inconsistent set", ["both given", "allowed: one of --variance, --sd"],
                "model", "add-effect", m, "ETA_X", "--block", "IIV", "--variance", "0.09", "--sd", "0.3")
        if m.read_bytes() != before:
            raise Failure("a refused or dry-run edit changed the model")
        return cases

    def spread(self):
        """A standard deviation typed where a variance is stored, and how each tool reading shows it."""
        m = self.scratch / "spread.model.json"
        self.raw("model", "new", m, "--id", "spread")
        as_sd = json.loads(self.raw("model", "add-effect", m, "ETA", "--block", "IIV", "--sd", "0.3", "--dry-run").stdout)
        as_variance = json.loads(
            self.raw("model", "add-effect", m, "ETA", "--block", "IIV", "--variance", "0.3", "--dry-run").stdout)
        t = self.scratch / "spread.oral.model.json"
        self.raw("model", "new", t, "--template", "one_compartment_oral")
        self.raw("model", "set-covariance", t, "ETA_CL", "ETA_CL", "0.3")
        review = json.loads(self.raw("model", "review", t).stdout)
        effect = review["random_effects"][0]["effects"][0]
        out = {
            "sd_0.3": {"stored_variance": as_sd["operations"][0]["variance"], "macro": as_sd["macro"]["resolved"]["ETA"]},
            "variance_0.3": {"stored_variance": as_variance["operations"][0]["variance"]},
            "review_of_variance_0.3": {"variance": effect["variance"], "sd": effect["sd"]},
            "holds": as_sd["operations"][0]["variance"] == 0.3 * 0.3 and as_variance["operations"][0]["variance"] == 0.3
            and as_sd["result_digest"] != as_variance["result_digest"] and abs(effect["sd"] - 0.3 ** 0.5) < 1e-15,
        }
        if not out["holds"]:
            raise Failure(f"spread: {out}")
        return out

    def batch(self):
        entry = {"claims": []}
        self.current = {"fixture": "batch", "commands": [], "claims": entry["claims"]}
        m = self.scratch / "batch.model.json"
        ops = self.scratch / "batch.ops.json"
        self.raw("model", "new", m, "--id", "batched")
        empty = m.read_bytes()
        leaves = [
            ["add-structural", m, "CL", "4", "--unit", "L/h", "--individual", "CL_i", "--mapping", "exponential",
             "--effect", "ETA_CL", "--block", "IIV", "--sd", "0.3"],
            ["add-structural", m, "V", "20", "--unit", "L", "--individual", "V_i", "--mapping", "none"],
            ["add-component", m, "one_compartment_linear", "PK", "--set", "administration=iv_bolus",
             "--set", "clearance=CL_i", "--set", "volume=V_i"],
            ["add-endpoint", m, "DV", "--component", "PK", "--prediction", "central_concentration",
             "--likelihood", "additive_normal", "--new-residual", "sigma_add=SIGMA=0.1:mg/L"],
        ]
        for leaf in leaves:
            done = self.raw("model", *leaf, "--to-batch", ops)
            if done.returncode != 0:
                raise Failure(f"batch leaf failed: {done.stderr}")
        count = len(json.loads(ops.read_text()))
        self.claim("leaves appended to a batch leave the model byte for byte", m.read_bytes() == empty,
                   operations=count)
        preview = json.loads(self.raw("model", "apply", m, "--op", f"@{ops}", "--preview").stdout)
        self.claim("a preview writes nothing and reports each operation's effect on the status",
                   m.read_bytes() == empty and preview["output"] is None and len(preview["preview"]["steps"]) == count
                   and preview["status"]["ready"],
                   steps=[{"index": s["index"], "operation": s["operation"], "compiles": s["compiles"],
                           "resolved": s["resolved"]} for s in preview["preview"]["steps"]])
        digest = preview["result_digest"]
        wrong = self.raw("model", "apply", m, "--op", f"@{ops}", "--expect-digest", "0" * 64)
        self.claim("a commit under another digest is refused and writes nothing",
                   wrong.returncode == 1 and m.read_bytes() == empty)
        committed = json.loads(self.raw("model", "apply", m, "--op", f"@{ops}", "--expect-digest", digest,
                                        "--require", "compiles").stdout)
        self.claim("the commit under the preview's digest writes exactly the previewed package",
                   hashlib.sha256(m.read_bytes()).hexdigest() == digest and committed["semantic_hash"]
                   == preview["semantic_hash"] and committed["diff"] == preview["diff"]
                   and self.raw("model", "show", m).stdout.strip() == preview["preview"]["after"].strip(),
                   result_digest=digest, semantic_hash=committed["semantic_hash"])
        before = m.read_bytes()
        failing = self.raw("model", "apply", m, "--op",
                           '[{"kind": "set_initial", "parameter": "CL", "value": 5.0}, '
                           '{"kind": "remove_parameter", "id": "NOPE"}]')
        self.claim("a list whose second operation fails names it and leaves the file byte for byte",
                   failing.returncode == 1 and "operation 1: remove_parameter" in failing.stderr
                   and m.read_bytes() == before, stderr_first_line=failing.stderr.splitlines()[0])
        self.current = None
        return entry

    def review(self):
        entry = {"claims": []}
        self.current = {"fixture": "review", "commands": [], "claims": entry["claims"]}
        covariate = "validation/basic/fixtures/simple_covariate.model.json"
        covariate_events = "validation/basic/fixtures/simple_covariate.events.json"
        oral = "fixtures/one_compartment_oral.model.json"
        oral_events = "fixtures/one_compartment_oral.events.json"
        samples = self.root / "validation/model_authoring/reports"
        alone = self.raw("model", "review", oral).stdout
        (samples / "review_oral.json").write_bytes((alone + ("" if alone.endswith("\n") else "\n")).encode())
        alone = json.loads(alone)
        self.claim("each parameter says the scale a fit steps it on and its start there",
                   [(p["estimated_on"], round(p["start_on_that_scale"], 6)) for p in alone["parameters"]
                    if p["id"] == "CL"] == [("log scale", 1.386294)],
                   parameters=[{k: p[k] for k in ("id", "estimated_on", "start_on_that_scale")}
                               for p in alone["parameters"]])
        box = self.scratch / "box.json"
        box.write_bytes(json.dumps({"bounds": [
            {"target": {"kind": "parameter", "id": "CL"}, "range": {"natural": [1.0, 4.5]}},
            {"target": {"kind": "parameter", "id": "V"}, "range": {"natural_offset": [None, 5.0]}},
        ]}).encode())
        listed = self.raw("model", "coordinates", oral, "--trust-region-bounds", box).stdout
        (samples / "coordinates_box.json").write_bytes((listed + ("" if listed.endswith("\n") else "\n")).encode())
        limits = {c["target"].get("id"): c.get("limits") for c in json.loads(listed)["coordinates"]}
        self.claim("a box in the model's units is shown on both scales, an open side as open",
                   [round(x, 6) for x in limits["CL"]["chart"]] == [0.0, 1.504077]
                   and limits["CL"]["start_inside"] and limits["V"]["natural"][0] is None
                   and abs(limits["V"]["natural"][1] - 25.0) < 1e-9 and limits["Ka"] is None,
                   limits=limits)
        block = alone["random_effects"][0]
        self.claim("every variance is reported as a variance with its standard deviation, every covariance with its correlation",
                   [(e["variance"], e["sd"]) for e in block["effects"]] == [(0.09, 0.3), (0.09, 0.3), (0.16, 0.4)]
                   and block["correlations"][0]["covariance"] == 0.01,
                   effects=block["effects"], correlations=block["correlations"])
        self.claim("each effect's entry is recognized by structure",
                   [i["mapping"] for i in alone["individual_parameters"]] == ["exponential"] * 3)
        self.claim("each residual parameter carries the scale its likelihood reads it on",
                   [(p["field"], p["meaning"]) for p in alone["endpoints"][0]["law"]["parameters"]]
                   == [("sigma_add", "sd"), ("sigma_prop", "sd_fraction_of_prediction")])
        unbound = json.loads(self.raw("model", "review", covariate).stdout)
        self.claim("without events a covariate requires binding and no data section is written",
                   unbound["covariates"][0]["binding"] == {"state": "requires_binding"} and "data" not in unbound)
        bound = self.raw("model", "review", covariate, "--events", covariate_events, "--evaluate").stdout
        (samples / "review_covariate_events.json").write_bytes((bound + ("" if bound.endswith("\n") else "\n")).encode())
        bound = json.loads(bound)
        self.claim("with events that declare it the covariate is declared, the checks pass and the model is evaluated",
                   bound["covariates"][0]["binding"]["state"] == "declared"
                   and bound["data"]["covariate_check"]["state"] == "passed"
                   and bound["data"]["evaluation"]["state"] == "evaluated",
                   unit_boundary=bound["data"]["unit_boundary"])
        refused = json.loads(self.raw("model", "review", covariate, "--events", oral_events, "--evaluate").stdout)
        self.claim("with events that do not, it is refused by name and nothing is evaluated",
                   refused["covariates"][0]["binding"]["state"] == "refused"
                   and refused["data"]["evaluation"]["state"] == "refused",
                   reason=refused["data"]["evaluation"]["reason"])
        states = json.loads(self.raw("model", "review", oral, "--events", oral_events, "--evaluate").stdout)
        simulated = json.loads(self.raw("simulate", oral, oral_events).stdout)
        evaluation = states["data"]["evaluation"]
        self.claim("record states are counted apart, and the evaluation is `mantra simulate`'s own predictions",
                   evaluation["records_by_state"] == {"aggregate": 0, "censored": 1, "excluded": 0, "missing": 1,
                                                      "observed": 10}
                   and [r["prediction"] for r in evaluation["first_records"]]
                   == [r["prediction"] for r in simulated[:len(evaluation["first_records"])]],
                   records_by_state=evaluation["records_by_state"], events_by_kind=states["data"]["events_by_kind"])
        self.current = None
        return entry

    def explain(self):
        components = json.loads(self.raw("model", "explain", "component").stdout)["kinds"]
        likelihoods = json.loads(self.raw("model", "explain", "likelihood").stdout)["kinds"]
        ran = 0
        for topic, kinds in (("component", components), ("likelihood", likelihoods)):
            for kind in kinds:
                e = json.loads(self.raw("model", "explain", topic, kind["kind"]).stdout)["example"]
                m = self.scratch / f"explain.{topic}.{kind['kind']}.json"
                base = [] if e["base"] == "empty" else ["--template", e["base"]]
                self.raw("model", "new", m, "--id", "example", *base)
                done = self.raw("model", "apply", m, "--op", json.dumps(e["operations"]), "--require", "compiles")
                if done.returncode != 0:
                    raise Failure(f"explain {topic} {kind['kind']}: its example does not compile: {done.stderr}")
                ran += 1
        return {"component_kinds": len(components), "likelihood_kinds": len(likelihoods),
                "examples_that_compile": ran, "holds": ran == len(components) + len(likelihoods)}


def is_edit(command):
    words = command.split()
    return len(words) > 2 and words[1] == "model" and words[2].split("-")[0] in ("add", "set", "remove", "apply",
                                                                                 "patch", "relate", "rename")


def number(value):
    return json.dumps(value)


def read_covariates(model):
    out = set()

    def walk(value):
        if isinstance(value, dict):
            op = value.get("op")
            if op in ("covariate", "has_covariate_occurred", "categorical_covariate_equals"):
                out.add(value["id"])
            if op in ("categorical_select", "categorical_condition"):
                out.add(value["covariate"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(model)
    return out


def declared_covariates(model):
    out = {c["id"] for c in model.get("covariates", [])}
    for port in (model.get("interface") or {}).get("inputs", []):
        out.add(port["covariate"])
    for block in model["random_effects"]:
        group = (block.get("level") or {}).get("group") or {}
        if "covariate" in group:
            out.add(group["covariate"])
    return out


def explicit_covariates(text, names):
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(name)}\b(?!\()", f"covariate({name})", text)
    return text


def domain_text(domain):
    if isinstance(domain, str):
        return domain
    (kind, bounds), = domain.items()
    if kind == "bounded":
        return f"bounded:{number(bounds['lower'])},{number(bounds['upper'])}"
    if kind == "greater_than":
        return f"greater-than:{number(bounds['lower'])}"
    if kind == "less_than":
        return f"less-than:{number(bounds['upper'])}"
    raise Failure(f"unknown domain {domain}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default=None)
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    mantra = pathlib.Path(args.mantra) if args.mantra else root / "target" / "release" / "mantra"
    if not mantra.exists():
        print(f"model_authoring: no binary at {mantra}; run `cargo build --release -p mantra-cli`", file=sys.stderr)
        return 1
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mantra-model-authoring-"))
    try:
        study = Study(root, mantra, scratch)
        macros = []
        for fixture in FIXTURES:
            granular = study.rebuild(fixture)
            edits = study.fixtures[-1]["edits"]
            entry = study.macro_rebuild(fixture, granular)
            entry["granular_edits"] = edits
            macros.append(entry)
        ux = {
            "macros": macros,
            "contract": study.contract(),
            "mistakes": study.mistakes(),
            "spread": study.spread(),
            "batch": study.batch(),
            "review": study.review(),
            "explain": study.explain(),
        }
        ux_claims = [c for m in macros for c in m["claims"]]
        for part in ("contract", "batch", "review"):
            ux_claims += ux[part]["claims"]
        ux["claims_total"] = len(ux_claims) + len(ux["mistakes"]) + 2
        ux["claims_failed"] = (sum(1 for c in ux_claims if not c["holds"])
                               + sum(1 for c in ux["mistakes"] if not c["holds"])
                               + (0 if ux["spread"]["holds"] else 1) + (0 if ux["explain"]["holds"] else 1))
        report = {
            "schema_version": SCHEMA,
            "fixtures": study.fixtures,
            "claims_total": sum(len(f["claims"]) for f in study.fixtures),
            "claims_failed": sum(1 for f in study.fixtures for c in f["claims"] if not c["holds"]),
            "ux": ux,
        }
        out = root / REPORT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
        print(f"model_authoring: {len(study.fixtures)} fixtures rebuilt, {report['claims_total']} claims hold; "
              f"issue #336: {ux['claims_total']} claims, {ux['claims_failed']} failed")
        if ux["claims_failed"]:
            return 1
        return 0
    except Failure as failure:
        print(f"model_authoring: {failure}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
