#!/usr/bin/env python3
"""The end-to-end synthetic project example (issue #274, the last Stage 2 item).

The issue's nine user workflows, run as one project: the CLI drives workflows 1 to 6, 8 and 9, and
a fresh R process drives workflow 7 (`validation/project_example/workflow7.R`) against the project
the CLI built, which the CLI then reopens. Every claim a workflow makes is checked here and the run
fails on the first one that does not hold. The report names occurrence ids, content ids and times
by stable aliases (the refs' names, the step names), so two runs write the same bytes; relations,
derivation kinds, captures, verdicts, counts, objectives and fingerprint equalities stay literal.

    project_example.py ROOT [--mantra PATH] [--rscript PATH]

Needs the release binary (`cargo build --release -p mantra-cli`) and the R package installed at
the current commit (`just check-r`), whose project functions this checks by name before it runs.
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

SCHEMA = "mantra.project-example-report/v1alpha1"
REPORT = "validation/project_example/reports/project_example.json"
INPUTS = "validation/project_example/inputs"
COMPOSITION = "validation/model_composition/fixtures"
LEGACY_BUNDLE = "validation/run-bundle/golden_bundle"
FIT_ARGS = ["--max-iterations", "200"]
R_FUNCTIONS = [
    "mantra_project_lineage",
    "mantra_project_extract",
    "mantra_project_transform",
    "mantra_project_new_step",
    "mantra_project_submit",
    "mantra_project_show",
]


class Failure(Exception):
    pass


class Example:
    def __init__(self, root, mantra, rscript, scratch):
        self.root = root
        self.mantra = mantra
        self.rscript = rscript
        self.scratch = scratch
        self.project = scratch / "project"
        self.aliases = {}
        self.workflows = []
        self.current = None
        self.elsewhere = None

    # ---- running ---------------------------------------------------------------------------

    def run(self, *args, expect_failure=False):
        command = [str(self.mantra), *[str(a) for a in args]]
        done = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        shown = " ".join(self.placeholder(str(a)) for a in args)
        if self.current is not None:
            self.current["commands"].append(f"mantra {shown}")
        if expect_failure:
            if done.returncode == 0:
                raise Failure(f"`mantra {shown}` was expected to be refused and was not")
            return done.stderr.strip()
        if done.returncode != 0:
            raise Failure(f"`mantra {shown}` failed:\n{done.stderr}")
        text = done.stdout.strip()
        return json.loads(text) if text.startswith(("{", "[")) else text

    def placeholder(self, text):
        if self.elsewhere is not None:
            text = text.replace(str(self.elsewhere), "$ELSEWHERE")
        text = text.replace(str(self.project), "$PROJECT").replace(str(self.scratch), "$SCRATCH")
        text = text.replace(str(self.root) + os.sep, "")
        # The page shows paths as the repository writes them, `/`-separated (issue #294).
        return text.replace(os.sep, "/") if os.sep != "/" else text

    def alias(self, identifier, name):
        if identifier and identifier not in self.aliases:
            self.aliases[identifier] = name
        return identifier

    def workflow(self, number, title):
        self.current = {"number": number, "title": title, "commands": [], "claims": []}
        self.workflows.append(self.current)

    def claim(self, text, holds, **evidence):
        self.current["claims"].append({"claim": text, "holds": bool(holds), "evidence": evidence})
        if not holds:
            raise Failure(f"workflow {self.current['number']}: {text}: {json.dumps(evidence, default=str)}")

    def p(self, *parts):
        return str(self.root.joinpath(*parts))

    def manifests(self, project=None):
        base = (project or self.project) / "manifests"
        return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*.json")}

    def objects_holding(self, hex_digest, project=None):
        base = (project or self.project) / "objects" / "sha256"
        return sorted(str(p.relative_to(base)) for p in base.rglob(hex_digest))

    def step(self, name, revision, view, command, args):
        self.run("project", "new-step", "--project", self.project, name, "--revision", revision,
                 "--view", view, "--command", command, "--", *args)
        return self.project / "steps" / name

    def submit(self, name, revision, view, command="fit", args=FIT_ARGS):
        step = self.step(name, revision, view, command, args)
        done = subprocess.run([str(self.mantra), "project", "submit", "--step", str(step), "--wait"],
                              cwd=self.root, capture_output=True, text=True)
        self.current["commands"].append(f"mantra project submit --step $PROJECT/steps/{name} --wait")
        attempt = json.loads(done.stdout)
        self.alias(attempt["attempt_id"], f"attempt:{name}")
        self.alias(attempt["analysis_id"], f"analysis:{name}")
        if attempt.get("run_id"):
            self.alias(attempt["run_id"], f"run:{name}")
        return attempt

    # ---- the workflows -----------------------------------------------------------------------

    def one(self):
        self.workflow(1, "Create a project; register the trial data cut and its view once; add a one-compartment root")
        created = self.run("project", "init", self.project, "--name", "synthetic-trial")
        self.alias(created["project_id"], "project")
        data = self.run("project", "add-data", "--project", self.project, self.p(INPUTS, "trial.events.json"), "--name", "trial")
        self.alias(data["data"]["data_id"], "data:trial")
        self.alias(data["view"]["view_id"], "trial")
        self.events_hex = data["data"]["payload"]["hex"]
        base = self.run("project", "add-model", "--project", self.project, self.p(INPUTS, "base.model.json"), "--name", "base")
        self.alias(base["revision_id"], "base")
        self.claim("the root is `created`, recorded, with no ancestor", base["derivation"] == {"kind": "created"} and base["capture"] == "recorded",
                   derivation=base["derivation"]["kind"], capture=base["capture"])
        self.claim("the trial events are one object in the store", len(self.objects_holding(self.events_hex)) == 1,
                   records=data["data"]["events"]["record_count"], subjects=data["data"]["events"]["subject_count"])

    def two(self):
        self.workflow(2, "Derive a two-compartment revision with a concise recorded transformation and an explanation")
        op = {"kind": "add_peripheral",
              "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"},
              "volume": {"id": "VP", "value": 40.0, "unit": "L", "domain": "positive"}}
        two = self.run("project", "transform", "--project", self.project, "base", "--op", json.dumps(op),
                       "--note", "a peripheral compartment: the late profiles fall slower than one compartment allows",
                       "--name", "two-compartment")
        self.alias(two["revision_id"], "two-compartment")
        derivation = two["derivation"]
        paths = [c["path"] for c in derivation.get("diff", {}).get("changes", [])]
        self.claim("the revision is `transformed_from` the root with the operation and its diff, capture recorded",
                   derivation["kind"] == "transformed_from" and derivation["source"] == self.aliasless("base")
                   and [o["kind"] for o in derivation["operations"]] == ["add_peripheral"] and two["capture"] == "recorded" and paths,
                   operations=[o["kind"] for o in derivation["operations"]], diff_paths=paths)
        compiled = {}
        for name in ["base", "two-compartment"]:
            out = self.scratch / f"{name}.model.json"
            extracted = self.run("project", "extract", "--project", self.project, name, "--model-file", out)
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
            inspected = self.run("inspect-model", out)
            compiled[name] = {"digest_matches": digest == extracted["model"]["digest"]["hex"],
                              "kernel": inspected["execution"]["kernel"] if isinstance(inspected.get("execution"), dict) and "kernel" in inspected["execution"] else inspected["scientific_model"]}
        self.claim("both revisions open from their own digests and compile", all(c["digest_matches"] for c in compiled.values()),
                   revisions=sorted(compiled))

    def aliasless(self, name):
        for identifier, alias in self.aliases.items():
            if alias == name:
                return identifier
        raise Failure(f"no id has the alias {name}")

    def three(self):
        self.workflow(3, "Start an independent alternative; compose components from several revisions with explicit mappings")
        pk = self.run("project", "add-model", "--project", self.project, self.p(COMPOSITION, "pk_oral_concentration.model.json"), "--name", "pk-alternative")
        pd = self.run("project", "add-model", "--project", self.project, self.p(COMPOSITION, "pd_effect_emax.model.json"), "--name", "pd-emax")
        self.alias(pk["revision_id"], "pk-alternative")
        self.alias(pd["revision_id"], "pd-emax")
        self.claim("the alternative is its own root, sharing no history with `base`", pk["derivation"] == {"kind": "created"},
                   derivation=pk["derivation"]["kind"])
        before = self.manifests()
        refused = self.run("project", "compose", "--project", self.project, self.p(COMPOSITION, "pkpd_effect_emax.composition.json"),
                           "--child", "pk=pd-emax", "--child", "pd=pk-alternative", expect_failure=True)
        self.claim("a composition whose children are not the ones the document pins is refused and writes nothing",
                   self.manifests() == before and "does not flatten" in refused, refusal=refused.splitlines()[-1][:160])
        composed = self.run("project", "compose", "--project", self.project, self.p(COMPOSITION, "pkpd_effect_emax.composition.json"),
                            "--child", "pk=pk-alternative", "--child", "pd=pd-emax",
                            "--note", "the alternative PK feeding an Emax effect", "--name", "pkpd")
        self.alias(composed["revision_id"], "pkpd")
        sources = composed["derivation"]["sources"]
        self.claim("the composite is `composed_from` both revisions, each with its component and id map; no single parent",
                   composed["derivation"]["kind"] == "composed_from" and len(sources) == 2 and all(s["mappings"] and s["components"] for s in sources),
                   sources=[{"source": self.aliases.get(s["source"]), "components": s["components"], "mapped_ids": len(s["mappings"])} for s in sources])
        # The composite's events name the children's endpoints; the composition workflow rebinds
        # them to the flattened names, from the model the project holds.
        flattened = self.scratch / "pkpd.model.json"
        self.run("project", "extract", "--project", self.project, "pkpd", "--model-file", flattened)
        rebound = self.scratch / "pkpd.events.json"
        self.run("compose-rebind-events", self.p(COMPOSITION, "pkpd_effect_emax.events.json"), "--model", flattened, "--output", rebound)
        design = self.run("project", "add-data", "--project", self.project, rebound, "--name", "pkpd-design")
        self.alias(design["view"]["view_id"], "pkpd-design")
        self.alias(design["data"]["data_id"], "data:pkpd-design")
        simulated = self.submit("simulate-pkpd", "pkpd", "pkpd-design", command="simulate", args=["--seed", "7"])
        self.claim("the composite executes: a simulation of it completes", simulated["execution"]["state"] == "completed",
                   state=simulated["execution"]["state"])

    def four(self):
        self.workflow(4, "Fit one revision twice from different starts, keep a failed attempt, fit another revision on the same data")
        first = self.submit("fit-base", "base", "trial")
        start = {"kind": "set_initial", "parameter": "CL", "value": 6.0}
        start_v = {"kind": "set_initial", "parameter": "V", "value": 15.0}
        second_start = self.run("project", "transform", "--project", self.project, "base", "--op", json.dumps([start, start_v]),
                                "--note", "a second start", "--name", "base-start-2")
        self.alias(second_start["revision_id"], "base-start-2")
        second = self.submit("fit-base-start-2", "base-start-2", "trial")
        weight = self.run("project", "transform", "--project", self.project, "base",
                          "--op", json.dumps({"kind": "add_covariate_effect", "individual_parameter": "CL_i", "covariate": "WT",
                                              "form": "power", "reference": 70.0,
                                              "coefficient": {"id": "THETA_WT_CL", "value": 0.75, "unit": "1", "domain": "real"}}),
                          "--note", "allometric clearance; the trial cut carries no body weight", "--name", "base-weight")
        self.alias(weight["revision_id"], "base-weight")
        failed = self.submit("fit-base-weight", "base-weight", "trial")
        self.claim("the attempt the fitter refused is recorded as failed, with its reason, beside the others",
                   failed["execution"]["state"] == "failed" and "covariate 'WT'" in (failed.get("failure") or "")
                   and first["execution"]["state"] == "completed" and second["execution"]["state"] == "completed",
                   states={"fit-base": first["execution"]["state"], "fit-base-start-2": second["execution"]["state"], "fit-base-weight": failed["execution"]["state"]},
                   failure=failed.get("failure"))
        warm = self.run("project", "transfer", "--project", self.project, "--from-attempt", first["attempt_id"], "--to", "two-compartment",
                        "--note", "the one-compartment estimates as the two-compartment start", "--name", "two-compartment-warm")
        self.alias(warm["revision_id"], "two-compartment-warm")
        transfer = warm["derivation"]["transfer"]
        self.claim("the warm start is `initialized_from` the fit attempt with the two-compartment structure as its base",
                   warm["derivation"]["kind"] == "initialized_from" and warm["derivation"]["base"] == self.aliasless("two-compartment")
                   and warm["derivation"]["attempt"] == first["attempt_id"] and transfer["kept_declared"] == ["Q", "VP"]
                   and transfer["source_status"]["converged"],
                   transferred=sorted(transfer["parameters"]), kept_declared=transfer["kept_declared"], source_status=transfer["source_status"])
        two = self.submit("fit-two-compartment", "two-compartment-warm", "trial")
        self.claim("the two-compartment fit completes on the same data", two["execution"]["state"] == "completed", state=two["execution"]["state"])
        runs = [self.run("project", "show", "--project", self.project, a["run_id"])["manifest"] for a in (first, second, two)]
        self.claim("every result references the one canonical events payload, stored once",
                   len({r["events"]["digest"]["hex"] for r in runs}) == 1 and runs[0]["events"]["digest"]["hex"] == self.events_hex
                   and len(self.objects_holding(self.events_hex)) == 1,
                   copies=len(self.objects_holding(self.events_hex)), results=len(runs))
        self.fits = {"fit-base": first, "fit-base-start-2": second, "fit-base-weight": failed, "fit-two-compartment": two}

    def five(self):
        self.workflow(5, "Compare compatible runs and save a decision with its reason; selecting deletes nothing")
        f = self.fits
        comparison = self.run("project", "compare", "--project", self.project, f["fit-base"]["attempt_id"],
                              f["fit-base-start-2"]["attempt_id"], f["fit-base-weight"]["attempt_id"], f["fit-two-compartment"]["attempt_id"],
                              "--note", "one and two compartments on the trial cut", "--name", "compared")
        self.alias(comparison["comparison_id"], "compared")
        standings = {self.aliases[c["attempt_id"]]: c["standing"]["kind"] for c in comparison["candidates"]}
        objectives = {self.aliases[r["attempt_id"]]: r for r in comparison["results"]}
        verdict = comparison["ranking"]["verdict"]
        self.claim("the failed attempt stays listed and counted; the compatible fits enter one ranking",
                   standings["attempt:fit-base-weight"] == "failed" and comparison["counts"]["failed"] == 1 and verdict == "commensurate",
                   standings=standings, counts=comparison["counts"], ranking=verdict)
        values = {name: round(r["objective"], 6) for name, r in objectives.items()}
        best = min(values, key=values.get)
        margin = min(v for k, v in values.items() if k != best) - values[best]
        self.claim("the two-compartment fit has the lowest objective under one declared objective, by more than 100",
                   best == "attempt:fit-two-compartment" and margin > 100 and all(r["converged"] for r in objectives.values()),
                   objectives=values, margin=round(margin, 6),
                   objective_name=sorted({r["objective_name"] for r in objectives.values()}))
        attempts_before = {k: v for k, v in self.manifests().items() if k.startswith(("attempts/", "runs/", "revisions/", "comparisons/"))}
        before = set(self.manifests())
        decision = self.run("project", "decide", "--project", self.project, "--comparison", "compared",
                            "--select", f["fit-two-compartment"]["attempt_id"],
                            "--rationale", "the two-compartment model fits the late profiles the one-compartment fits miss, from either start",
                            "--criterion", "lowest LaplaceContinuous objective among converged fits on one data cut",
                            "--name", "selected")
        self.alias(decision["decision_id"], "selected")
        after = self.manifests()
        self.claim("the decision writes one manifest and changes or removes nothing",
                   before < set(after) and len(set(after) - before) == 1 and all(after[k] == v for k, v in attempts_before.items()),
                   written=len(set(after) - before), counts=decision["counts"], outcome=decision["outcome"]["kind"])

    def six(self):
        self.workflow(6, "Correct the trial data; show what needs recomputation; keep the earlier evidence on its cut")
        corrected = self.run("project", "add-data", "--project", self.project, self.p(INPUTS, "trial_corrected.events.json"),
                             "--corrects", "trial", "--reason", "subject s07's dose was entered as 1000 mg; 100 mg was given",
                             "--name", "trial-corrected")
        self.alias(corrected["view"]["view_id"], "trial-corrected")
        self.alias(corrected["data"]["data_id"], "data:trial-corrected")
        self.alias(corrected["correction"]["correction_id"], "correction")
        stale = self.run("project", "stale", "--project", self.project)
        listed = sorted(self.aliases.get(a["analysis_id"], a["analysis_id"]) for a in stale["analyses"])
        expected = sorted(f"analysis:{name}" for name in self.fits)
        self.claim("exactly the four fit analyses on the earlier cut require recomputation",
                   listed == expected and stale["counts"].get("requires_recomputation") == 4, analyses=listed, counts=stale["counts"])
        before_attempts = {k: v for k, v in self.manifests().items() if k.startswith(("attempts/", "runs/", "comparisons/", "decisions/"))}
        redo = self.submit("fit-two-compartment-corrected", "two-compartment-warm", "trial-corrected")
        stale = self.run("project", "stale", "--project", self.project)
        states = {self.aliases[a["analysis_id"]]: a["recomputation"]["state"] for a in stale["analyses"]}
        predicted = {self.aliases[a["analysis_id"]]: a["fingerprint_on_latest"] for a in stale["analyses"]}
        redo_analysis = self.run("project", "show", "--project", self.project, redo["analysis_id"])["manifest"]
        self.claim("the refit on the corrected cut is found by fingerprint; the other three still require recomputation",
                   states["analysis:fit-two-compartment"] == "recomputed" and predicted["analysis:fit-two-compartment"] == redo_analysis["fingerprint"]
                   and sorted(v for k, v in states.items() if k != "analysis:fit-two-compartment") == ["requires_recomputation"] * 3,
                   states=states)
        after = self.manifests()
        self.claim("the attempts, runs, comparison and decision on the earlier cut are unchanged",
                   all(after[k] == v for k, v in before_attempts.items()), unchanged=len(before_attempts))
        comparison = self.run("project", "compare", "--project", self.project, self.fits["fit-two-compartment"]["attempt_id"], redo["attempt_id"])
        data_cut = next(c for c in comparison["checks"] if c["rule"] == "data_cut")
        self.claim("the earlier fit and the refit differ in data cut, so they are kept out of one ranking",
                   not data_cut["holds"] and comparison["ranking"]["verdict"] == "incompatible",
                   ranking=comparison["ranking"]["verdict"], data_cut_holds=data_cut["holds"])
        self.redo = redo

    def seven(self):
        self.workflow(7, "Reopen from a fresh R process, retrieve a complete model by reference, extend it, simulate downstream")
        out = self.scratch / "workflow7.json"
        command = [str(self.rscript), self.p("validation", "project_example", "workflow7.R"), str(self.project), str(out)]
        done = subprocess.run(command, cwd=self.root, capture_output=True, text=True,
                              env={**os.environ, "MANTRA_CLI": str(self.mantra)})
        self.current["commands"].append("Rscript validation/project_example/workflow7.R $PROJECT $SCRATCH/workflow7.json")
        if done.returncode != 0:
            raise Failure(f"workflow 7 in R failed:\n{done.stdout}\n{done.stderr}")
        r = json.loads(out.read_text())
        self.alias(r["extended_revision"], "r-extended")
        self.alias(r["simulation_attempt"], "attempt:r-simulate")
        self.claim("R resolved the selected attempt's revision by its name and wrote its exact bytes",
                   r["selected_revision"] == self.aliasless("two-compartment-warm") and r["extracted_digest_matches"],
                   selected=self.aliases.get(r["selected_revision"]))
        shown = self.run("project", "show", "--project", self.project, r["extended_revision"])["manifest"]
        self.claim("the CLI reads the revision R recorded: `transformed_from` the selected one, by the R frontend",
                   shown["derivation"]["kind"] == "transformed_from" and shown["derivation"]["source"] == r["selected_revision"]
                   and shown["agent"]["frontend"] == "mantra-r" and shown["capture"] == "recorded",
                   operations=[o["kind"] for o in shown["derivation"]["operations"]], frontend=shown["agent"]["frontend"])
        attempt = self.run("project", "show", "--project", self.project, r["simulation_attempt"])["manifest"]
        self.claim("the downstream simulation R submitted completed and is in the CLI's run table",
                   attempt["execution"]["state"] == "completed"
                   and any(row["attempt_id"] == r["simulation_attempt"] for row in self.run("project", "runs", "--project", self.project)["rows"]),
                   state=attempt["execution"]["state"])

    def eight(self):
        self.workflow(8, "Export a standalone run and a multi-run archive; move them to an empty store; verify and reproduce")
        archive = self.scratch / "archive"
        manifest = self.run("project", "export", "--project", self.project, "--archive", archive)
        elsewhere = pathlib.Path(tempfile.mkdtemp(prefix="mantra-elsewhere-"))
        self.elsewhere = elsewhere
        try:
            moved = elsewhere / "archive"
            shutil.move(str(archive), moved)
            imported_dir = elsewhere / "imported"
            verification = self.run("project", "import", "--archive", moved, "--into", imported_dir)
            self.claim("the archive holds every payload once and imports into an empty store that verifies",
                       verification["valid"] and len(self.objects_holding(self.events_hex, imported_dir)) == 1,
                       payloads=len(manifest["payloads"]), operations_unavailable=len(manifest.get("operations_unavailable", [])))
            bundle = elsewhere / "selected.bundle"
            self.run("project", "materialize", "--project", imported_dir, self.fits["fit-two-compartment"]["attempt_id"], "--bundle", bundle)
            verified = self.run("verify-bundle", bundle)
            self.claim("the selected run materializes from the moved store as a bundle the standalone verifier accepts",
                       verified["valid"], errors=verified.get("errors", []))
            bundle_manifest = json.loads((bundle / "manifest.json").read_text())
            refit = elsewhere / "refit.json"
            analysis = self.run("project", "show", "--project", imported_dir, self.fits["fit-two-compartment"]["analysis_id"])["manifest"]
            recorded = [part for key, value in sorted(analysis["arguments"].items())
                        for part in (f"--{key.replace('_', '-')}", str(value))]
            self.run("fit", bundle / bundle_manifest["model"]["path"], bundle / bundle_manifest["events"]["path"], *recorded, "--output", refit)
            original = json.loads((bundle / next(a["path"] for a in bundle_manifest["artifacts"] if a["kind"] == "fit_estimates")).read_text())
            again = json.loads(refit.read_text())
            same = original["objective"] == again["objective"] and [p["value"] for p in original["model"]["parameters"]] == [p["value"] for p in again["model"]["parameters"]]
            self.claim("refitting the materialized model and events reproduces the objective and estimates bit for bit on this engine",
                       same, objective=round(original["objective"], 6))
            restricted = elsewhere / "restricted"
            restricted_manifest = self.run("project", "export", "--project", self.project, "--archive", restricted, "--withhold-data")
            restricted_dir = elsewhere / "restricted-import"
            done = subprocess.run([str(self.mantra), "project", "import", "--archive", str(restricted), "--into", str(restricted_dir)],
                                  cwd=self.root, capture_output=True, text=True)
            self.current["commands"].append("mantra project import --archive $ELSEWHERE/restricted --into $ELSEWHERE/restricted-import")
            restricted_verification = json.loads(done.stdout)
            self.claim("a restricted archive withholds the data, says what it cannot do, and does not verify as whole",
                       not restricted_verification["valid"] and restricted_verification["counts"].get("payloads_withheld", 0) > 0
                       and restricted_manifest.get("operations_unavailable", []),
                       withheld=restricted_verification["counts"].get("payloads_withheld"),
                       operations_unavailable=len(restricted_manifest.get("operations_unavailable", [])))
        finally:
            shutil.rmtree(elsewhere, ignore_errors=True)

    def nine(self):
        self.workflow(9, "Import a legacy step and bundle with unknown history; keep the sources; branch from them")
        legacy = self.run("project", "add-model", "--project", self.project, self.p(INPUTS, "legacy", "run5.model.json"),
                          "--imported-from", self.p(INPUTS, "legacy", "run5.ctl"), "--adapter", "hand-translation",
                          "--note", "translated by hand from run5.ctl; nobody recorded how", "--name", "legacy-run5")
        self.alias(legacy["revision_id"], "legacy-run5")
        ctl_hex = hashlib.sha256(pathlib.Path(self.p(INPUTS, "legacy", "run5.ctl")).read_bytes()).hexdigest()
        self.claim("the hand translation is `imported_from` its control stream with unknown capture, and the control stream is kept",
                   legacy["derivation"]["kind"] == "imported_from" and legacy["capture"] == "unknown"
                   and len(self.objects_holding(ctl_hex)) == 1, adapter=legacy["derivation"]["adapter"], capture=legacy["capture"])
        ingested = self.run("project", "record-attempt", "--project", self.project, "--bundle", self.p(LEGACY_BUNDLE), "--name", "legacy-fit")
        self.alias(ingested["attempt_id"], "attempt:legacy-fit")
        legacy_revision = self.run("project", "show", "--project", self.project,
                                   self.run("project", "show", "--project", self.project, ingested["analysis_id"])["manifest"]["model"])["manifest"]
        self.alias(legacy_revision["revision_id"], "legacy-bundle-model")
        self.claim("the legacy bundle becomes an attempt whose model is imported with unknown history, nothing invented",
                   legacy_revision["derivation"]["kind"] == "imported_from" and legacy_revision["capture"] == "unknown",
                   state=ingested["execution"]["state"])
        branch = self.run("project", "transform", "--project", self.project, "legacy-run5",
                          "--op", json.dumps({"kind": "set_initial", "parameter": "CL", "value": 4.0}),
                          "--note", "a new branch from the legacy model", "--name", "legacy-branch")
        self.alias(branch["revision_id"], "legacy-branch")
        lineage = self.run("project", "lineage", "--project", self.project, "legacy-branch")
        edges = [(e["relation"], e["capture"]) for e in lineage["ancestors"]]
        self.claim("the branch is recorded on top of the unknown history, which the lineage shows as unknown",
                   edges == [("transformed_from", "recorded"), ("imported_from", "unknown")], edges=edges)

    def close(self):
        self.workflow(0, "The project as a whole")
        verification = self.run("project", "verify", "--project", self.project)
        self.claim("the project verifies", verification["valid"], counts=verification["counts"])
        lineage = self.run("project", "lineage", "--project", self.project, "base")
        descendants = sorted({self.aliases.get(e["revision"], e["revision"]) for e in lineage["descendants"]})
        self.claim("the root's lineage reaches every revision derived from it, and no assessment is an ancestry edge",
                   descendants == sorted(["two-compartment", "two-compartment-warm", "base-start-2", "base-weight", "r-extended"])
                   and not any("compar" in e["relation"] for e in lineage["ancestors"] + lineage["descendants"]),
                   descendants=descendants)
        self.run_table = self.run("project", "runs", "--project", self.project)
        listing = self.run("project", "ls", "--project", self.project, "--kind", "revisions")
        self.graph = []
        for revision in listing["revisions"]:
            derivation = revision["derivation"]
            sources = []
            if derivation["kind"] == "transformed_from":
                sources = [("transformed_from", derivation["source"])]
            elif derivation["kind"] == "composed_from":
                sources = [("composed_from", s["source"]) for s in derivation["sources"]]
            elif derivation["kind"] == "initialized_from":
                sources = [("initialized_from_base", derivation["base"]), ("initialized_from_attempt", derivation["attempt"])]
            self.graph.append({
                "revision": self.aliases.get(revision["revision_id"], "<other>"),
                "derivation": derivation["kind"],
                "capture": revision["capture"],
                "sources": [{"relation": r, "source": self.aliases.get(i, "<other>")} for r, i in sources],
            })

    # ---- the report --------------------------------------------------------------------------

    def normalized(self, value):
        if isinstance(value, dict):
            return {self.normalized(k): self.normalized(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.normalized(v) for v in value]
        if isinstance(value, str):
            for identifier in sorted(self.aliases, key=len, reverse=True):
                value = value.replace(identifier, self.aliases[identifier])
            value = re.sub(r"(rev|data|view|an|cmp|dec|cor):[0-9a-f]{64}", r"\1:<id>", value)
            value = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z", "<time>", value)
            return self.placeholder(value)
        return value

    def report(self):
        rows = []
        for row in self.run_table["rows"]:
            rows.append({
                "attempt": self.aliases.get(row["attempt_id"], "attempt:<other>"),
                "command": row["command"],
                "revision": self.aliases.get(row["revision_id"], "<other>"),
                "view": self.aliases.get(row["view_id"], "<other>"),
                "execution_state": row["execution_state"],
                "scientific_status": row.get("scientific_status"),
                "objective": round(row["result"]["objective"], 6) if row.get("result") else None,
                "objective_name": row["result"]["objective_name"] if row.get("result") else None,
                "converged": row["result"]["converged"] if row.get("result") else None,
            })
        order = {w["number"]: w for w in self.workflows}
        return self.normalized({
            "schema_version": SCHEMA,
            "workflows": [order[n] for n in sorted(order) if n] + [order[0]],
            "run_table": sorted(rows, key=lambda r: r["attempt"]),
            "revisions": sorted(self.graph, key=lambda r: r["revision"]),
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default="target/release/mantra")
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    mantra = (root / args.mantra).resolve()
    rscript = shutil.which(args.rscript) or args.rscript
    checks = "c(" + ",".join(f"exists('{f}')" for f in R_FUNCTIONS) + ")"
    probe = subprocess.run([rscript, "-e", f"suppressMessages(library(mantra)); cat(paste({checks}, collapse=' '))"],
                           capture_output=True, text=True)
    if probe.returncode != 0 or "FALSE" in probe.stdout:
        sys.exit("the installed R package lacks the project functions this example drives "
                 f"({', '.join(R_FUNCTIONS)}); run `just check-r` to install it at this commit")
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mantra-project-example-"))
    example = Example(root, mantra, rscript, scratch)
    try:
        for workflow in (example.one, example.two, example.three, example.four, example.five,
                         example.six, example.seven, example.eight, example.nine, example.close):
            workflow()
    except Failure as failure:
        sys.exit(f"project example: {failure}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = root / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(example.report(), indent=2, sort_keys=True) + "\n").encode())
    print(f"wrote {REPORT}: {sum(len(w['claims']) for w in example.workflows)} claims, all hold")


if __name__ == "__main__":
    main()
