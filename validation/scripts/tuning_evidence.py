#!/usr/bin/env python3
"""The tuning sweep evidence (issue #176, validation/tuning/README.md).

Every acceptance item of the issue, run through the binary on one 30-subject synthetic population
(`fixtures/tuning/population30.events.json`, `tuning_inputs.py`) and the basic one-compartment
model. Each scenario checks its claims and the run fails on the first one that does not hold. The
report names attempts, inventories, reports, comparisons and decisions by stable aliases (a
candidate's label and the trial's role), so two runs write the same bytes; statuses, reasons,
metric values, counts, outcome digests and equalities stay literal.

    tuning_evidence.py ROOT [--mantra PATH]

Needs the release binary (`cargo build --release -p mantra-cli`).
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
import time

SCHEMA = "mantra.tuning-evidence/v1alpha1"
REPORT = "validation/tuning/reports/tuning.json"
MODEL = "validation/basic/fixtures/simple_initial.model.json"
EVENTS = "fixtures/tuning/population30.events.json"
ATTEMPT = re.compile(r"\b(?:fit|evaluate-population)-\d{8}-\d{6}-[0-9a-f]{4}\b")
CONTENT = re.compile(r"\b(tinv|tun|cmp|dec|rev|an|view):[0-9a-f]{64}\b")
FINGERPRINT = re.compile(r"\bafp1:[0-9a-f]{64}\b")


class Failure(Exception):
    pass


def peripheral():
    return [{"kind": "add_peripheral",
             "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"},
             "volume": {"id": "VP", "value": 20.0, "unit": "L", "domain": "positive"}}]


def gates(**overrides):
    base = {"converged": True, "completed": False, "uncertainty_qualified": False,
            "conditional_hessian_audit_clear": False}
    base.update(overrides)
    return base


class Evidence:
    def __init__(self, root, mantra, scratch):
        self.root = root
        self.mantra = mantra
        self.scratch = scratch
        self.scenarios = []
        self.current = None
        self.labels = {}
        self.digests = {}
        self.env = dict(os.environ, MANTRA_CLI=str(mantra))

    # ---- running ---------------------------------------------------------------------------

    def run(self, *args, expect_failure=False):
        command = [str(self.mantra), *[str(a) for a in args]]
        done = subprocess.run(command, cwd=self.root, capture_output=True, text=True, env=self.env)
        if expect_failure:
            if done.returncode == 0:
                raise Failure(f"expected a refusal: {' '.join(command)}")
            return self.normalize(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else done.stdout)
        if done.returncode != 0:
            raise Failure(f"{' '.join(command)}: {done.stderr}")
        return json.loads(done.stdout)

    def normalize(self, text):
        text = str(text)
        text = ATTEMPT.sub("<attempt>", text)
        text = FINGERPRINT.sub(lambda m: self.labels.get(m.group(0), "<fingerprint>"), text)
        text = CONTENT.sub(lambda m: f"<{m.group(1)}>", text)
        return text.replace(str(self.scratch), "$SCRATCH")

    def digest(self, value):
        """An outcome digest by a stable alias (D1, D2, ... in the order first seen): a digest
        carries the request hash, which names the base revision by an id that carries its
        recording time, so only its equalities are the same from run to run."""
        return self.digests.setdefault(value, f"D{len(self.digests) + 1}")

    def scenario(self, key, title):
        self.current = {"key": key, "title": title, "claims": [], "facts": {}}
        self.scenarios.append(self.current)
        print(f"== {key}: {title}", flush=True)

    def claim(self, text, holds, **evidence):
        self.current["claims"].append({"claim": text, "holds": bool(holds)})
        if not holds:
            raise Failure(f"{self.current['key']}: {text}: {json.dumps(evidence, default=str)}")

    def fact(self, key, value):
        self.current["facts"][key] = value

    # ---- projects and requests -------------------------------------------------------------

    def project(self, name):
        path = self.scratch / name
        self.run("project", "init", path, "--name", name)
        revision = self.run("project", "add-model", MODEL, "--project", path)["revision_id"]
        view = self.run("project", "add-data", EVENTS, "--project", path)["view"]["view_id"]
        return path, revision, view

    def request(self, revision, view, axes, selection, name, arguments=("--max-iterations", "60"),
                **extra):
        document = {
            "schema_version": "mantra.tuning-request/v1alpha1",
            "base": {"revision": revision, "view": view,
                     "analysis": {"command": "fit", "arguments": list(arguments)}},
            "axes": axes,
            "max_candidates": 64,
            "selection": selection,
            "seed": 176,
        }
        document.update(extra)
        path = self.scratch / f"{name}.tuning-request.json"
        path.write_bytes(json.dumps(document, indent=2).encode())
        return path

    def tune(self, project, request, *extra):
        report = self.run("project", "tune", "--project", project, "--request", request, "--wait",
                          *extra)
        for candidate in report["candidates"]:
            self.labels[candidate["key"]] = candidate["label"]
        return report

    def candidates(self, report):
        """What each candidate shows, with its attempts counted by role and state."""
        rows = []
        for c in report["candidates"]:
            trials = {}
            for a in c.get("attempts", []):
                key = f"{a['role']}{'' if a.get('fold') is None else a['fold']}:{a['state']}"
                trials[key] = trials.get(key, 0) + 1
            rows.append({
                "label": c["label"],
                "status": c["status"],
                "reason": self.normalize(c.get("reason") or ""),
                "objective_name": c.get("objective_name"),
                "converged": c.get("converged"),
                "metrics": {k: {"name": v["name"], "value": v["value"], "unit": v["unit"]}
                            for k, v in sorted(c.get("metrics", {}).items())},
                "unscored": {k: self.normalize(v) for k, v in sorted(c.get("unscored", {}).items())},
                "counted_coordinates": len(c.get("counted_coordinates", [])),
                "trials": dict(sorted(trials.items())),
            })
        return rows

    def outcome(self, report):
        outcome = report["outcome"]
        selected = None
        if outcome["kind"] == "selected":
            selected = next(c["label"] for c in report["candidates"] if c["key"] == outcome["candidate"])
        return {"kind": outcome["kind"], "selected": selected, "reason": outcome.get("reason"),
                "study": report["study"], "stop": report["stop"]["condition"],
                "considered": report["stop"]["considered"],
                "comparison": report.get("comparison") is not None,
                "decision": report.get("decision") is not None,
                "by_status": report["counts"]["by_status"],
                "rationale": self.normalize(report["rationale"])}

    def verify(self, project):
        verified = self.run("project", "verify", "--project", project)
        return verified["valid"], verified["counts"]

    def show(self, project, ident):
        return self.run("project", "show", "--project", project, ident)["manifest"]

    def reconciles(self, report):
        counted = sum(report["counts"]["by_status"].values())
        return counted == report["counts"]["candidates"] == len(report["candidates"])

    # ---- scenarios -------------------------------------------------------------------------

    def dry_run(self):
        self.scenario("dry_run", "a mixed structural and analysis sweep, planned and never run")
        project, revision, view = self.project("dry")
        request = self.request(revision, view, [
            {"id": "compartments", "target": "model",
             "values": [{"id": "one"}, {"id": "two", "operations": peripheral()}]},
            {"id": "quadrature", "target": "fit.marginal_approximation", "values": [
                {"id": "laplace", "value": {"kind": "laplace_continuous"}},
                {"id": "agq1", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 1}},
                {"id": "agq3", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 3}}]},
            {"id": "coordinates", "target": "fit.latent_coordinates",
             "values": [{"id": "centered", "value": "centered"},
                        {"id": "noncentered", "value": "non-centered"}]},
        ], {"gates": gates(), "order": [{"metric": "objective", "direction": "minimize"}],
            "ties": {"rule": "canonical_order"}}, "dry",
            constraints=[{"when": {"compartments": "two", "quadrature": "agq3"},
                          "reason": "three-node quadrature is tried on the one-compartment model only"}])
        before = self.verify(project)
        plan = self.run("project", "tune", "--project", project, "--request", request, "--dry-run")
        after = self.verify(project)
        labels = {c["key"]: c["label"] for c in plan["candidates"]}
        self.labels.update(labels)
        tuples = []
        for t in plan["tuples"]:
            d = t["disposition"]
            tuples.append({"index": t["index"], "values": t["values"], "disposition": d["kind"],
                           "candidate": labels.get(d.get("candidate")), "reason": d.get("reason"),
                           "detail": self.normalize(d.get("detail", ""))[:160]})
        self.fact("counts", plan["counts"])
        self.fact("estimate", plan["estimate"])
        self.fact("tuples", tuples)
        self.fact("candidates", [{"label": c["label"], "tuples": c["tuples"],
                                  "objective_declaration": c["objective_declaration"],
                                  "base_model": c["base_model"]} for c in plan["candidates"]])
        self.fact("notes", [self.normalize(n) for n in plan["notes"]])
        counts = plan["counts"]
        self.claim("candidates, duplicates and infeasible tuples are every tuple",
                   counts["candidates"] + counts["duplicates"] + counts["infeasible"] == counts["tuples"] == 12)
        self.claim("one adaptive node is the Laplace objective: the tuple is a duplicate, evaluated once",
                   tuples[2]["disposition"] == "duplicate" and tuples[2]["candidate"] == tuples[0]["candidate"])
        self.claim("the fitter refuses non-centered coordinates outside the joint optimizer, in its own words",
                   all(t["reason"] == "refused_by_fitter" and "non-centered" in t["detail"]
                       for t in tuples if t["values"][2] == "noncentered" and t["reason"] != "constraint_excluded"))
        self.claim("the declared exclusion names its reason",
                   [t["index"] for t in tuples if t["reason"] == "constraint_excluded"] == [10, 11])
        self.claim("every transformation compiles: the two-compartment candidates are not base models",
                   all(not c["base_model"] for c in plan["candidates"] if c["tuples"][0] >= 6))
        self.claim("the dry run says before anything runs that the objectives cannot all be ranked",
                   any("2 objective declarations" in n for n in plan["notes"]))
        self.claim("the dry run records nothing and runs nothing",
                   before == after and not any((project / "jobs").glob("*")), before=before, after=after)

    def held_out_sweep(self):
        self.scenario("sweep", "a held-out sweep with a failed fit, selected and recorded")
        project, revision, view = self.project("sweep")
        self.sweep_project = (project, revision, view)
        axes = [
            {"id": "model", "target": "model", "values": [
                {"id": "one"}, {"id": "two", "operations": peripheral()},
                {"id": "broken", "operations": [{"kind": "set_initial", "parameter": "CL", "value": 1e300}]}]},
            {"id": "optimizer", "target": "fit.optimizer",
             "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"}]},
        ]
        selection = {"gates": gates(), "order": [{"metric": "held_out_objective", "direction": "minimize"}],
                     "ties": {"tolerance": {"held_out_objective": 1e-6}, "rule": "canonical_order"}}
        evaluation = {"held_out": {"folds": 3},
                      "information_criterion": {"sample_size": "informative_records"}}
        self.sweep_request = lambda name, concurrency, threads: self.request(
            revision, view, axes, selection, name,
            arguments=("--max-iterations", "60", "--threads", str(threads)),
            evaluation=evaluation, runtime={"concurrency": concurrency})
        request = self.sweep_request("sweep", 3, 2)
        report = self.tune(project, request)
        self.sweep_report = report
        rows = self.candidates(report)
        self.fact("candidates", rows)
        self.fact("outcome", self.outcome(report))
        self.fact("digest", self.digest(report["scientific_outcome_digest"]))
        by_label = {r["label"]: r for r in rows}
        self.claim("counts by status reconcile to the frozen inventory", self.reconciles(report))
        self.claim("the transformed model whose fit cannot run fails by name and is kept",
                   by_label["c5"]["status"] == "failed" and "not numerically positive definite" in by_label["c5"]["reason"]
                   and by_label["c6"]["status"] == "failed")
        ineligible = [r for r in rows if r["status"] == "ineligible"]
        self.claim("every ineligible candidate names the gate it failed",
                   ineligible and all(r["reason"].startswith("failed ") for r in ineligible))
        self.claim("a held-out score left unscored says why, and is never a value",
                   all("held_out_objective" not in r["metrics"] and "did not converge" in why
                       for r in rows for key, why in r["unscored"].items() if key == "held_out_objective")
                   and any(r["unscored"] for r in rows))
        eligible = [r for r in rows if r["status"] in ("selected", "eligible_not_selected")]
        best = min(r["metrics"]["held_out_objective"]["value"] for r in eligible)
        selected = next(r for r in rows if r["status"] == "selected")
        self.claim("the selected candidate has the best held-out score among the eligible",
                   abs(selected["metrics"]["held_out_objective"]["value"] - best) <= 1e-6)
        self.claim("every score is named after its law: held_out(LaplaceContinuous, 3 folds), aic(LaplaceContinuous)",
                   all(r["metrics"]["held_out_objective"]["name"] == "held_out(LaplaceContinuous, 3 folds)"
                       and r["metrics"]["aic"]["name"] == "aic(LaplaceContinuous)" for r in eligible))
        decision = self.show(project, report["decision"])
        comparison = self.show(project, report["comparison"])
        standings = [c["standing"]["kind"] for c in comparison["candidates"]]
        self.fact("comparison_standings", {kind: standings.count(kind) for kind in sorted(set(standings))})
        self.fact("decision", {"outcome": decision["outcome"]["kind"], "counts": decision["counts"],
                               "criteria": [self.normalize(c) for c in decision["criteria"]]})
        self.claim("the decision selects the report's attempt from the comparison of every full-data attempt",
                   decision["outcome"]["attempt_id"] == report["outcome"]["attempt_id"]
                   and len(standings) == 6 and standings.count("failed") == 2)
        self.claim("the decision excludes the ineligible candidates with their reasons",
                   decision["counts"]["excluded"] == sum(1 for r in rows if r["status"] == "ineligible"))
        valid, counts = self.verify(project)
        self.fact("store_counts", {k: v for k, v in counts.items() if not k.startswith("payloads")})
        self.claim("the project verifies, the report held to every attempt's activity link", valid)

    def rerun_and_export(self):
        self.scenario("rerun_export", "a rejected candidate rerun, and the selected run exported")
        project, _, _ = self.sweep_project
        report = self.sweep_report
        rejected = next(c for c in report["candidates"] if c["status"] == "eligible_not_selected")
        old = next(a["attempt_id"] for a in rejected["attempts"] if a["role"] == "full")
        shown_before = self.run("project", "tune-show", "--project", project, report["report_id"])
        rerun = self.run("project", "tune-rerun", "--project", project, "--report", report["report_id"],
                         "--candidate", rejected["label"])
        original = self.show(project, old)
        shown_after = self.run("project", "tune-show", "--project", project, report["report_id"])
        self.fact("rerun", {"candidate": rejected["label"], "state": rerun["execution"]["state"],
                            "same_fingerprint": rerun["fingerprint"] == original["fingerprint"],
                            "same_analysis": rerun["analysis_id"] == original["analysis_id"],
                            "new_attempt": rerun["attempt_id"] != old})
        self.claim("the rerun is a new attempt of the same resolved analysis, linked to the one it repeats",
                   rerun["attempt_id"] != old and rerun["fingerprint"] == original["fingerprint"]
                   and rerun["analysis_id"] == original["analysis_id"] and rerun["activity"]["rerun_of"] == old)
        self.claim("the report and the earlier attempt are untouched",
                   shown_before == shown_after and original["execution"]["state"] == "completed")
        bundle = self.scratch / "export"
        manifest = self.run("project", "tune-export", "--project", project, "--report",
                            report["report_id"], "--bundle", bundle)
        kinds = sorted(a["kind"] for a in manifest["artifacts"])
        away = self.scratch / "sweep-away"
        project.rename(away)
        verified = self.run("verify-bundle", bundle)
        away.rename(project)
        stored = (project / "manifests" / "tuning-reports" / (report["report_id"].replace(":", "-") + ".json")).read_bytes()
        exported = next(a for a in manifest["artifacts"] if a["kind"] == "tuning_report")
        self.fact("export", {"artifact_kinds": kinds, "valid_without_project": verified["valid"],
                             "verified_files": verified["verified_files"],
                             "report_by_digest": exported["sha256"] == hashlib.sha256(stored).hexdigest()})
        self.claim("the export verifies with the project moved away", verified["valid"])
        self.claim("the export carries the report and inventory by digest, the report as the store holds it",
                   "tuning_report" in kinds and "tuning_inventory" in kinds
                   and exported["sha256"] == hashlib.sha256(stored).hexdigest())
        self.claim("the export is a new bundle naming the selected run's",
                   manifest["bundle_id"].startswith(report["outcome"]["attempt_id"] + "-tuned-"))

    def storage(self):
        self.scenario("storage", "candidate runs share one dataset; bundles are on demand")
        project, _, _ = self.sweep_project
        report = self.sweep_report

        def size(path):
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

        events_bytes = (self.root / EVENTS).stat().st_size
        events_objects = sum(1 for p in (project / "objects").rglob("*") if p.is_file()
                             and p.stat().st_size == events_bytes)
        full = [a["attempt_id"] for c in report["candidates"] for a in c["attempts"]
                if a["role"] == "full" and a["state"] == "completed"]
        materialized = 0
        for attempt in full:
            target = self.scratch / f"materialized-{attempt}"
            self.run("project", "materialize", "--project", project, attempt, "--bundle", target)
            materialized += size(target)
        runs = sum(1 for _ in (project / "manifests" / "runs").glob("*.json"))
        self.fact("storage", {"events_document_bytes": events_bytes, "events_objects": events_objects,
                              "run_records": runs, "completed_full_runs": len(full),
                              "materialized_full_runs_events_copies": len(full)})
        self.claim("the data is stored once however many trials read it", events_objects == 1)
        self.claim("each standalone bundle carries its own copy of the data the store holds once",
                   materialized >= len(full) * events_bytes)

    def determinism(self):
        self.scenario("determinism", "fresh, one-at-a-time, other-thread-count and resumed executions agree")
        project, _, _ = self.sweep_project
        digest = self.sweep_report["scientific_outcome_digest"]
        fresh = self.tune(project, self.sweep_request("sweep-serial", 1, 1))
        self.claim("a fresh execution one trial at a time on one thread gives the same outcome digest",
                   fresh["scientific_outcome_digest"] == digest and fresh["inventory"] != self.sweep_report["inventory"])
        started = self.run("project", "tune", "--project", project, "--request",
                           self.sweep_request("sweep-interrupted", 2, 2))
        job_dir = pathlib.Path(started["job_dir"])
        deadline = time.time() + 120
        while time.time() < deadline:
            listed = (job_dir / "children").read_text().split() if (job_dir / "children").exists() else []
            if len(listed) >= 5:
                break
            time.sleep(0.1)
        self.run("job", "cancel", job_dir)
        subprocess.run([str(self.mantra), "job", "attach", str(job_dir)], capture_output=True, env=self.env)
        time.sleep(2)
        cancelled = [c for c in (job_dir / "children").read_text().split()
                     if self.run("job", "status", c)["state"] == "cancelled"]
        resumed = self.run("project", "tune-resume", "--project", project, "--inventory",
                           started["inventory"], "--wait")
        trials = [(c["label"], a["role"], a.get("fold"), a["state"]) for c in resumed["candidates"]
                  for a in c["attempts"]]
        completed = [t for t in trials if t[3] in ("completed", "partial", "failed")]
        # How many trials were in flight when the driver was cancelled is timing; that one was,
        # and what the resume did with it, is not.
        self.fact("resume", {"driver_cancelled_a_trial": len(cancelled) >= 1,
                             "cancelled_attempts_retained": any(t[3] == "cancelled" for t in trials),
                             "duplicated_completed_trials": len(completed) - len(set(completed))})
        self.claim("cancelling the driver cancelled its trial in flight", len(cancelled) >= 1)
        self.claim("the resume kept every completed trial once and every cancelled attempt on record",
                   len(completed) == len(set(completed)) and any(t[3] == "cancelled" for t in trials))
        self.claim("the resumed report has the same outcome digest", resumed["scientific_outcome_digest"] == digest)

    def selection_rules(self):
        self.scenario("selection_rules", "ties, no eligible candidate, incompatible objectives, accuracy/cost")
        project, revision, view = self.project("rules")
        optimizers = [{"id": "optimizer", "target": "fit.optimizer",
                       "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"}]}]
        quadrature = [{"id": "quadrature", "target": "fit.marginal_approximation", "values": [
            {"id": "laplace", "value": {"kind": "laplace_continuous"}},
            {"id": "agq3", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 3}}]}]
        tolerance = [{"id": "tolerance", "target": "fit.gradient_tolerance",
                      "values": [{"id": "tight", "value": 1e-7}, {"id": "loose", "value": 1e-2}]}]
        ic = {"information_criterion": {"sample_size": "informative_records"}}
        cases = [
            ("tie_canonical", optimizers, {"gates": gates(), "order": [{"metric": "objective", "direction": "minimize"}],
                                           "ties": {"tolerance": {"objective": 1e-3}, "rule": "canonical_order"}}, {}),
            ("tie_indeterminate", optimizers, {"gates": gates(), "order": [{"metric": "objective", "direction": "minimize"}],
                                               "ties": {"tolerance": {"objective": 1e-3}, "rule": "indeterminate"}}, {}),
            ("no_eligible", optimizers, {"gates": gates(uncertainty_qualified=True),
                                         "order": [{"metric": "objective", "direction": "minimize"}],
                                         "ties": {"rule": "canonical_order"}}, {}),
            ("incompatible", quadrature, {"gates": gates(), "order": [{"metric": "bic", "direction": "minimize"}],
                                          "ties": {"rule": "canonical_order"}}, ic),
            ("objective_class", quadrature, {"gates": gates(objective_class="LaplaceContinuous"),
                                             "order": [{"metric": "bic", "direction": "minimize"}],
                                             "ties": {"rule": "canonical_order"}}, ic),
            ("accuracy_objective", tolerance, {"gates": gates(converged=False),
                                               "order": [{"metric": "objective", "direction": "minimize"}],
                                               "ties": {"rule": "canonical_order"}}, {}),
            ("accuracy_cost", tolerance, {"gates": gates(converged=False),
                                          "constraints": [{"metric": "objective", "within": 0.05}],
                                          "order": [{"metric": "iterations", "direction": "minimize"}],
                                          "ties": {"rule": "canonical_order"}}, {}),
        ]
        results = {}
        for name, axes, selection, evaluation in cases:
            arguments = ("--max-iterations", "60", "--no-uncertainty")
            request = self.request(revision, view, axes, selection, f"rules-{name}", arguments=arguments,
                                   evaluation=evaluation)
            report = self.tune(project, request)
            results[name] = {"outcome": self.outcome(report),
                             "statuses": {c["label"]: c["status"] for c in report["candidates"]},
                             "metrics": {c["label"]: {k: v["value"] for k, v in sorted(c.get("metrics", {}).items())}
                                         for c in report["candidates"]}}
        self.fact("cases", results)
        r = results
        self.claim("a tie within the declared tolerance goes to the first in canonical order",
                   r["tie_canonical"]["outcome"]["selected"] == "c1" and "tie" in r["tie_canonical"]["outcome"]["rationale"])
        self.claim("a tie under the indeterminate rule selects nothing, with a recorded decision",
                   r["tie_indeterminate"]["outcome"]["reason"] == "tie" and r["tie_indeterminate"]["outcome"]["decision"])
        self.claim("no eligible candidate is an indeterminate decision, never a fallback",
                   r["no_eligible"]["outcome"]["reason"] == "no_eligible_candidate"
                   and r["no_eligible"]["outcome"]["decision"]
                   and set(r["no_eligible"]["statuses"].values()) == {"ineligible"})
        self.claim("Laplace and adaptive-quadrature objectives are never ranked together",
                   r["incompatible"]["outcome"]["reason"] == "incompatible_objectives"
                   and "objective declaration" in r["incompatible"]["outcome"]["rationale"])
        self.claim("a declared objective class ranks one of them, the other ineligible by name",
                   r["objective_class"]["outcome"]["selected"] == "c1"
                   and r["objective_class"]["statuses"]["c2"] == "ineligible")
        self.claim("a tolerance sweep is an accuracy/cost study: its objectives are never ordered",
                   r["accuracy_objective"]["outcome"]["study"] == "accuracy_cost"
                   and r["accuracy_objective"]["outcome"]["reason"] == "incompatible_objectives")
        self.claim("it selects by cost among the settings that agree within the declared amount",
                   r["accuracy_cost"]["outcome"]["kind"] == "selected")

    def stopping(self):
        self.scenario("stopping", "early stopping and the budget, in canonical order")
        project, revision, view = self.project("stopping")
        axes = [{"id": "model", "target": "model",
                 "values": [{"id": "one"}, {"id": "two", "operations": peripheral()}]},
                {"id": "optimizer", "target": "fit.optimizer",
                 "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"},
                            {"id": "lbfgs", "value": "lbfgs"}]}]
        selection = {"gates": gates(), "order": [{"metric": "objective", "direction": "minimize"}],
                     "ties": {"tolerance": {"objective": 1e-3}, "rule": "canonical_order"}}
        stop = {"kind": "no_improvement", "metric": "objective", "patience": 1}
        results = {}
        for name, extra in [("stop_serial", {"stopping": stop, "runtime": {"concurrency": 1}}),
                            ("stop_concurrent", {"stopping": stop, "runtime": {"concurrency": 3}}),
                            ("budget", {"budget": {"max_candidates_run": 3}, "runtime": {"concurrency": 2}})]:
            request = self.request(revision, view, axes, selection, f"stopping-{name}",
                                   arguments=("--max-iterations", "60", "--no-uncertainty"), **extra)
            report = self.tune(project, request)
            statuses = {c["label"]: c["status"] for c in report["candidates"]}
            not_considered = sum(1 for s in statuses.values() if s in ("not_run_stopped", "past_stop_point"))
            outcome = self.outcome(report)
            if name == "stop_concurrent":
                # Which candidates were launched past the stop point is timing; together with the
                # ones never launched they are the same count, and hash as one.
                outcome["by_status"] = None
            results[name] = {"outcome": outcome, "not_considered_after_stop": not_considered,
                             "digest": self.digest(report["scientific_outcome_digest"]),
                             "statuses": statuses if name != "stop_concurrent" else None}
        self.fact("cases", results)
        serial = results["stop_serial"]
        self.claim("the stopping rule stopped the sweep on completed evidence in canonical order",
                   serial["outcome"]["stop"] == "stopping_rule" and serial["not_considered_after_stop"] >= 1)
        self.claim("candidates after the stop are never run, and never compared",
                   all(s == "not_run_stopped" for s in list(serial["statuses"].values())[serial["outcome"]["considered"]:]))
        self.claim("more trials in flight change who was launched past the stop, never the outcome digest",
                   results["stop_concurrent"]["digest"] == serial["digest"]
                   and results["stop_concurrent"]["not_considered_after_stop"] == serial["not_considered_after_stop"])
        self.claim("the budget is its own stop condition and status",
                   results["budget"]["outcome"]["stop"] == "budget"
                   and list(results["budget"]["statuses"].values()).count("not_run_budget") == 3)

    def mixture_count(self):
        self.scenario("mixture_count", "a mixture's class count as a typed model axis")
        project, revision, view = self.project("mixture")
        axes = [{"id": "classes", "target": "model", "values": [
            {"id": "one"},
            {"id": "two", "operations": [{"kind": "add_population_mixture", "id": "COHORT",
                                          "classes": ["SLOW", "FAST"],
                                          "weights": {"kind": "fit", "initial": [0.5, 0.5]},
                                          "split": [{"parameter": "CL", "values": [3.0, 6.0]}]}]}]},
            {"id": "optimizer", "target": "fit.optimizer",
             "values": [{"id": "rtr", "value": "rtr"}]}]
        selection = {"gates": gates(), "order": [{"metric": "bic", "direction": "minimize"}],
                     "ties": {"rule": "canonical_order"}}
        request = self.request(revision, view, axes, selection, "mixture",
                               arguments=("--max-iterations", "80", "--no-uncertainty"),
                               evaluation={"information_criterion": {"sample_size": "informative_records"}})
        report = self.tune(project, request)
        rows = self.candidates(report)
        self.fact("candidates", rows)
        self.fact("outcome", self.outcome(report))
        by_label = {r["label"]: r for r in rows}
        self.claim("the mixture candidate counts its class weight among its estimated coordinates",
                   by_label["c2"]["counted_coordinates"] == by_label["c1"]["counted_coordinates"] + 2)
        self.claim("both class counts are ranked by BIC, one selected",
                   report["outcome"]["kind"] == "selected" and self.reconciles(report))

    def cancelled(self):
        self.scenario("cancelled", "a trial cancelled while the sweep runs on")
        project, revision, view = self.project("cancelled")
        axes = [{"id": "quadrature", "target": "fit.marginal_approximation", "values": [
            {"id": "laplace", "value": {"kind": "laplace_continuous"}},
            {"id": "agq9", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 9}}]}]
        selection = {"gates": gates(objective_class="LaplaceContinuous"),
                     "order": [{"metric": "objective", "direction": "minimize"}],
                     "ties": {"rule": "canonical_order"}}
        request = self.request(revision, view, axes, selection, "cancelled",
                               arguments=("--max-iterations", "200", "--no-uncertainty", "--threads", "1"),
                               runtime={"concurrency": 1})
        plan = self.run("project", "tune", "--project", project, "--request", request, "--dry-run")
        slow = plan["candidates"][1]["key"]
        started = self.run("project", "tune", "--project", project, "--request", request)
        jobs = project / "jobs"
        deadline = time.time() + 120
        target = None
        while time.time() < deadline and target is None:
            for directory in jobs.glob("fit-*"):
                req = json.loads((directory / "request.json").read_text()) if (directory / "request.json").exists() else {}
                activity = (req.get("project") or {}).get("activity") or {}
                if activity.get("member") == slow and (directory / "supervisor.json").exists():
                    target = directory
            time.sleep(0.05)
        self.run("job", "cancel", target)
        report = None
        driver = pathlib.Path(started["job_dir"])
        subprocess.run([str(self.mantra), "job", "attach", str(driver)], capture_output=True, env=self.env)
        report = json.loads((driver / "tuning-report.json").read_text())
        rows = {c["label"]: c for c in report["candidates"]}
        self.fact("statuses", {k: v["status"] for k, v in rows.items()})
        self.fact("outcome", self.outcome(report))
        self.claim("the cancelled candidate is its own status, counted, never selected",
                   rows["c2"]["status"] == "cancelled" and self.reconciles(report)
                   and report["outcome"]["kind"] == "selected" and rows["c1"]["status"] == "selected")

    def close(self):
        report = {"schema_version": SCHEMA,
                  "inputs": {"model": MODEL, "events": EVENTS},
                  "scenarios": self.scenarios,
                  "claims": sum(len(s["claims"]) for s in self.scenarios),
                  "held": sum(1 for s in self.scenarios for c in s["claims"] if c["holds"])}
        target = self.root / REPORT
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
        print(f"wrote {REPORT}: {report['held']}/{report['claims']} claims hold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--mantra", type=pathlib.Path)
    args = parser.parse_args()
    root = args.root.resolve()
    mantra = (args.mantra or root / "target" / "release" / "mantra").resolve()
    if not mantra.exists():
        print(f"{mantra} is missing: cargo build --release -p mantra-cli", file=sys.stderr)
        return 2
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mantra-tuning-evidence-"))
    try:
        evidence = Evidence(root, mantra, scratch)
        evidence.dry_run()
        evidence.held_out_sweep()
        evidence.rerun_and_export()
        evidence.storage()
        evidence.determinism()
        evidence.selection_rules()
        evidence.stopping()
        evidence.mixture_count()
        evidence.cancelled()
        evidence.close()
    except Failure as failure:
        print(f"FAILED: {failure}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
