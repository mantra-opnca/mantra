#!/usr/bin/env python3
"""Bayesian covariate search against FREM, the full fixed-effects model, SCM+ and COSSAC (issues
#379 and #368, docs/bayesian-covariate-search.md, docs/group-lasso.md): what each method says of
every parameter-covariate relationship, as a distribution, against the truth.

The design is `covariates_bayesian_common.py`'s (after Pourzanjani and Davis, doi
10.1002/psp4.70198): a two-compartment infusion simulated by NumPy alone, CL, V1, Q and V2 by
standardized correlated covariates, a share of the relationships non-zero with effects of 1, 0.5,
0.25 and 0.05. Per replicate the base model is fitted and a draw bank built, and then:

Bayesian arms (a posterior per relationship; selected where its central 95% interval excludes 0):
- `direct_rhs_gibbs`, `direct_bgl_gibbs`: the full dictionary under a grouped regularized
  horseshoe or a Bayesian group LASSO, sampled on the original records by Metropolis-within-Gibbs
  (`postre export`, then `mantra fit --optimizer metropolis-gibbs`), every other parameter free;
- `direct_rhs`, `direct_bgl`: the same two by NUTS, a cross-check of the Gibbs arms on the
  replicates a tier affords (about half a second a transition at 40 subjects and 40 coefficients);
- `bank_rhs`, `bank_bgl`: the same priors as references on the draw bank (`postre projpred`,
  `reference_only`), which never solves the model again;
- `direct_rhs_matched`: the direct horseshoe with what the bank holds (the residual parameters)
  held at the base fit, the locations and Omega sampled as the bank samples them (by Gibbs): the arm the
  paired comparison reads beside `bank_rhs`. The two still differ in Omega's prior, which the
  export record states.

Estimator arms (an estimate and its normal sampling law):
- `exact_ffem`: the full fixed-effects model, every coefficient estimated (`mantra fit`);
- `bank_ffem`, `bank_frem`: the bank's full model and FREM (`postre full-model`, `postre frem`);
- `native_frem`: the FREM model itself (`mantra frem construct`, `fit`, `report`).

Selection arms (a selected set; the selected structure is then refitted without penalty, so a
selected relationship has an estimate and an interval that is conditional on its selection, and
one left out is an effect of zero):
- `scm_plus`: SCM+ on the draw bank (`postre stepwise`, `scm_plus`), and `scm_plus_exact`, the
  same on exact refits (`--exact`) where a tier affords it: one 40-subject dataset of the full
  dictionary had not finished in 18 minutes;
- `cossac`: the conventional COSSAC on Laplace refits (`mantra search-covariates`);
- `lasso`: the exact group LASSO at its cross-validated penalty (`postre lasso --exact`), and the
  same penalty through the catalog optimizer (`mantra fit --optimizer group-lasso`, issue #368),
  the two held to the same point.

Every arm with a fitted model or a posterior sample is scored on a test set simulated from the
truth (`mantra held-out-density`): the posterior predictive density for a sample, the plug-in one
for a fit, by one estimator. A failed arm stays in its cell's denominator as a failure.

`--mode smoke` (every commit): one small cell, one replicate, short chains. `--mode pilot`: one
replicate of each size, timed, for the protocol's replicate counts. `--mode full` (on demand): the
frozen protocol (`validation/covariates_bayesian/protocol.json`).
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import covariates_bayesian_common as common  # noqa: E402
import evidence_tier  # noqa: E402
from covariates_bayesian_common import PARAMETERS, read_json, write_json  # noqa: E402

LAYER = "validation/covariates_bayesian"
SEED = 379_000
Z = 1.959963984540054
RHS = {"kind": "regularized_horseshoe", "global": {"kind": "half_cauchy", "scale": 0.032},
       "local": {"kind": "half_cauchy", "scale": 1.0}, "slab": {"kind": "student_t", "df": 3.0, "scale": 0.5}}
BGL = {"kind": "bayesian_group_lasso", "rate": {"kind": "gamma", "shape": 1.0, "rate": 0.001}}
# The horseshoe's funnel: a small step, as Stan users set `adapt_delta` for this prior. At the
# default 0.8 the calibration pilot's horseshoe diverged in 14% of its transitions, at 0.99 in 0.1%.
NUTS = {"target_acceptance": 0.99}
BAYESIAN = ["direct_rhs_gibbs", "direct_bgl_gibbs", "direct_rhs", "direct_bgl", "bank_rhs", "bank_bgl",
            "direct_rhs_matched"]
# The arms read from the draw bank.
BANK_ARMS = ["bank_rhs", "bank_bgl", "bank_ffem", "bank_frem", "scm_plus"]
# The arms sampled by NUTS on the records: a cross-check of the Gibbs arms where a tier affords it.
NUTS_ARMS = ["direct_rhs", "direct_bgl"]
# The arms a tier runs only on its smaller cells' first replicates (its `nuts` rule): NUTS, and
# SCM+ on exact refits, whose cost grows with every candidate it tests.
COSTLY_ARMS = [*NUTS_ARMS, "scm_plus_exact"]
ESTIMATORS = ["exact_ffem", "bank_ffem", "bank_frem", "native_frem"]
SELECTORS = ["scm_plus", "scm_plus_exact", "cossac", "lasso"]
ARMS = BAYESIAN + ESTIMATORS + SELECTORS
KIND = {**{a: "posterior" for a in BAYESIAN}, **{a: "sampling_law" for a in ESTIMATORS},
        **{a: "post_selection" for a in SELECTORS}}
# Relationships whose draws are kept for the posterior figure (the paper's Figure 3 reads V1 by age).
FOCUS_DRAWS = 400

# Tiers. `cells`: (subjects, share non-zero). `chains`: (chains, warm-up, kept) per NUTS fit; the
# Gibbs sampler runs four times as long. `skip`: arms a tier leaves out, by name, with the reason.
TIERS = {
    "smoke": {"covariates": 2, "cells": [(30, 0.5)], "replicates": 1, "test": 30, "bank_draws": 300,
              "chains": (2, 80, 80), "effect_draws": 100, "lpd_thin": 10,
              "skip": {"native_frem": "left to validation/postre/many's smoke tier",
                       "bank_frem": "left to validation/postre/many's smoke tier"}},
    "pilot": {"covariates": 10, "cells": [(12, 0.5), (40, 0.5), (300, 0.5)], "replicates": 1, "test": 300,
              "bank_draws": 1000, "chains": (4, 500, 1000), "effect_draws": 200, "lpd_thin": 40, "skip": {},
              "command_seconds": 3600,
              "nuts": {"largest_subjects": 12, "replicates": 1,
                       "reason": "run at 12 subjects on the first replicate only"}},
}


def tier(mode, root):
    if mode == "pilot":
        # A timing run: its cells and chain lengths may be set for one size at a time.
        spec = dict(TIERS["pilot"])
        if os.environ.get("PILOT_SUBJECTS"):
            spec["cells"] = [(int(n), 0.5) for n in os.environ["PILOT_SUBJECTS"].split(",")]
        if os.environ.get("PILOT_EFFECT_SCALE"):
            spec["effect_scale"] = float(os.environ["PILOT_EFFECT_SCALE"])
        if os.environ.get("PILOT_COMMAND_SECONDS"):
            spec["command_seconds"] = int(os.environ["PILOT_COMMAND_SECONDS"])
        if os.environ.get("PILOT_REPLICATES"):
            spec["replicates"] = int(os.environ["PILOT_REPLICATES"])
        if os.environ.get("PILOT_CHAINS"):
            spec["chains"] = tuple(int(v) for v in os.environ["PILOT_CHAINS"].split(","))
        return spec
    if mode in TIERS:
        return TIERS[mode]
    protocol = read_json(root / LAYER / "protocol.json")
    return protocol["study"]


def cells_of(spec):
    """The tier's cells: `(subjects, share)` pairs under the tier's own effect scale and replicate
    counts, or objects naming their own (`effect_scale`, `replicates`), which is how one protocol
    holds the paper's grid and a reduced-effect grid. A cell's name carries a scale other than 1."""
    out = []
    for cell in spec["cells"]:
        if isinstance(cell, dict):
            n, share = cell["subjects"], cell["share_nonzero"]
            scale = cell.get("effect_scale", spec.get("effect_scale", 1.0))
            count = cell.get("replicates", None)
            extra = {k: cell[k] for k in ("costly_largest_subjects", "skip") if k in cell}
        else:
            (n, share), scale, count, extra = cell, spec.get("effect_scale", 1.0), None, {}
        name = f"n{n}_s{int(round(100 * share)):02d}" + ("" if scale == 1.0 else f"_e{int(round(100 * scale)):02d}")
        out.append({"cell": name, "subjects": n, "share_nonzero": share, "effect_scale": scale,
                    "replicates": replicates_of(spec, n) if count is None else count, **extra})
    return out


def replicates_of(spec, subjects):
    """A cell's replicate count: one number, or one per number of subjects."""
    count = spec["replicates"]
    return count[str(subjects)] if isinstance(count, dict) else count


def summary_of(draws):
    """A relationship's posterior summary from its draws."""
    q = np.quantile(draws, [0.025, 0.25, 0.5, 0.75, 0.975])
    return {"estimate": float(np.mean(draws)), "sd": float(np.std(draws, ddof=1)), "lower": float(q[0]),
            "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]), "upper": float(q[4]),
            "selected": bool(q[0] > 0.0 or q[4] < 0.0)}


def normal_law(estimate, se):
    if se is None or not np.isfinite(se):
        return {"estimate": estimate, "selected": None}
    return {"estimate": estimate, "sd": se, "lower": estimate - Z * se, "upper": estimate + Z * se,
            "selected": bool(abs(estimate) > Z * se)}


class Replicate:
    def __init__(self, root, mode, spec, cell, k, threads):
        self.root, self.mode, self.spec, self.k, self.threads = root, mode, spec, k, threads
        self.n, self.share, self.cell = cell["subjects"], cell["share_nonzero"], cell["cell"]
        self.cell_spec = cell
        self.count = spec["covariates"]
        self.seed = SEED + 1000 * int(round(100 * self.share))
        self.effects = common.truth(self.seed, self.count, self.share, cell["effect_scale"])
        self.pairs = sorted(self.effects)
        self.work = root / "target/covariates_bayesian" / mode / self.cell / f"r{k:03d}"
        if self.work.exists():
            shutil.rmtree(self.work)
        self.work.mkdir(parents=True)
        self.binary = Path(os.environ.get("MANTRA_BINARY", root / "target/release/mantra")).resolve()
        self.out = {"cell": self.cell, "subjects": self.n, "share": self.share, "replicate": k, "arms": {},
                    "failures": {}, "skipped": {**spec.get("skip", {}), **cell.get("skip", {})}}
        self.mode = mode
        self.focus = set(self.pairs[:4]) if mode == "smoke" else {f"V1_i~{common.covariates(self.count)[0]}",
                                                                   f"CL_i~{common.covariates(self.count)[0]}",
                                                                   f"CL_i~{common.covariates(self.count)[4 % self.count]}",
                                                                   f"V1_i~{common.covariates(self.count)[4 % self.count]}"}

    def nuts_here(self):
        """Whether this replicate runs the NUTS arms: the tier's largest size and replicate count."""
        rule = self.spec.get("nuts")
        if rule is None:
            return True
        largest = self.cell_spec.get("costly_largest_subjects", rule["largest_subjects"])
        return self.n <= largest and self.k < rule["replicates"]

    # -- plumbing ---------------------------------------------------------------------------------

    def mantra(self, argv, threads=True):
        extra = ["--threads", str(self.threads)] if threads else []
        limit = self.spec.get("command_seconds")
        try:
            result, seconds = common.run(self.binary, [*argv, *extra], self.root, timeout=limit)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"mantra {' '.join(argv[:2])}: not finished in {limit} s") from None
        if result.returncode != 0:
            raise RuntimeError(f"mantra {' '.join(argv[:2])}: {result.stderr.strip()[-500:]}")
        return seconds

    def attempt(self, name, action):
        only = os.environ.get("PILOT_ARMS") if self.mode == "pilot" else None
        if only and name not in only.split(","):
            self.out["skipped"][name] = "not in this pilot"
        if name in COSTLY_ARMS and not self.nuts_here():
            self.out["skipped"][name] = self.spec["nuts"]["reason"]
        if name in self.out["skipped"]:
            return None
        if name in BANK_ARMS and self.on_bank is None:
            self.out["failures"][name] = "no bank: " + self.out["bank"]["refused"]
            return None
        try:
            return action()
        except (RuntimeError, KeyError, StopIteration, IndexError, FileNotFoundError, ValueError) as error:
            self.out["failures"][name] = str(error).replace(f"{self.root}/", "")[-500:]
            self.out["arms"].pop(name, None)
            return None

    def request(self, **sections):
        document = {
            "schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": [p for _, p in PARAMETERS], "seed": 379,
                     "design": {"kind": "importance_draws", "draws": self.spec["bank_draws"]}},
            "candidates": {"groups": common.candidate_groups(self.count)},
        }
        document.update(sections)
        return document

    def write_request(self, name, **sections):
        path = self.work / f"{name}.request.json"
        write_json(path, self.request(**sections))
        return path

    def lpd(self, name, model, source_flag, source):
        """The held-out density of `name` on the test set; recorded on the arm."""
        target = self.work / f"{name}.lpd.json"
        seconds = self.mantra(["held-out-density", str(model), str(self.test), "--request", str(self.lpd_request),
                               source_flag, str(source), "--output", str(target)])
        report = read_json(target)
        return {"estimand": report["estimand"], "value": report.get("log_predictive_density"),
                "monte_carlo_standard_error": report.get("monte_carlo_standard_error"),
                "subject_standard_error": report.get("subject_standard_error"),
                "per_subject": [s["log_predictive_density"] for s in report["subjects"]],
                "failed_subjects": len(report["failures"]), "qualified": report["qualified"],
                "parameter_draws": report["parameter_draws"], "seconds": seconds}

    def keep_draws(self, draws_by_pair):
        return {pair: [round(float(v), 5) for v in values[:: max(1, len(values) // FOCUS_DRAWS)][:FOCUS_DRAWS]]
                for pair, values in draws_by_pair.items() if pair in self.focus}

    # -- inputs -----------------------------------------------------------------------------------

    def inputs(self):
        w = self.work
        self.events, self.test, self.model, self.fit, self.bank = (
            w / "events.json", w / "test.json", w / "null.model.json", w / "fit.json", w / "bank.json")
        write_json(self.events, common.simulate(self.seed, self.k, self.n, self.count, self.effects))
        # One test set per cell, the same for every replicate.
        write_json(self.test, common.simulate(self.seed, 1_000_000, self.spec["test"], self.count, self.effects,
                                              prefix="t"))
        write_json(self.model, common.null_model())
        self.lpd_request = w / "lpd.request.json"
        write_json(self.lpd_request, {
            "schema_version": "mantra.held-out-density-request/v1alpha1", "seed": 379,
            "thin": self.spec["lpd_thin"], "effect_draws": self.spec["effect_draws"],
            "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0}, "minimum_effective_sample_size": 5.0})
        self.out["events_sha256"] = hashlib.sha256(self.events.read_bytes()).hexdigest()
        seconds = self.mantra(["fit", str(self.model), str(self.events), "--output", str(self.fit),
                                "--max-iterations", "1000"])
        fit = read_json(self.fit)
        self.out["base_fit"] = {"objective": fit["objective"], "converged": fit["converged"], "seconds": seconds}
        self.common = [str(self.model), str(self.events), "--fit-result", str(self.fit)]
        self.base_request = self.write_request("base")
        # The bank arms read the draw bank; every other arm reads the candidate dictionary from
        # the fit and the request alone (no `--bank`), so a base fit the bank refuses costs only
        # the bank arms, by the bank's own reason.
        self.on_bank = None
        try:
            seconds = self.mantra(["postre", "bank", *self.common, "--request", str(self.base_request),
                                   "--output", str(self.bank)])
            checks = read_json(self.bank)["checks"]
            self.out["bank"] = {"built": True, "seconds": seconds, "passed": checks["passed"],
                                "problems": checks.get("problems", []),
                                "smallest_effective_sample_size": checks["smallest_effective_sample_size"],
                                "largest_pareto_k": checks["largest_pareto_k"],
                                "base_estimate_minus_laplace": checks["base_estimate"] - checks["base_laplace"]}
            self.on_bank = [*self.common, "--bank", str(self.bank)]
        except RuntimeError as error:
            self.out["bank"] = {"built": False, "refused": str(error)[-400:]}
        self.out["arms"]["null"] = {"kind": "plug_in", "lpd": self.lpd("null", self.model, "--fit-result", self.fit)}

    def export(self, name, prior, nuisance, groups=None):
        """A structure's package, prior and held request; the full dictionary without `groups`."""
        request = self.write_request(f"{name}.export", export={
            "prior": prior, "nuisance": nuisance, "coefficient_scale": "per_unit"})
        w = self.work
        paths = {"model": w / f"{name}.model.json", "prior": w / f"{name}.prior.json",
                 "held": w / f"{name}.held.json", "record": w / f"{name}.export.json"}
        chosen = [flag for g in (groups or []) for flag in ("--group", g)]
        self.mantra(["postre", "export", *self.common, "--request", str(request), *chosen,
                     "--output-model", str(paths["model"]), "--output-prior", str(paths["prior"]),
                     "--output-held", str(paths["held"]), "--output", str(paths["record"])], threads=False)
        record = read_json(paths["record"])
        # Coefficient parameter id -> relationship.
        paths["coefficients"] = {unit["parameter"]: unit["label"].split(":")[0] for unit in record["units"]}
        paths["request"] = request
        paths["held"] = paths["held"] if paths["held"].exists() else None
        return paths

    # -- Bayesian arms ----------------------------------------------------------------------------

    def direct(self, name, prior, optimizer, nuisance):
        exported = self.export(name, prior, nuisance)
        chains, warmup, kept = self.spec["chains"]
        if optimizer == "metropolis-gibbs":
            warmup, kept = 4 * warmup, 4 * kept
        rules = self.work / f"{name}.sampling.json"
        write_json(rules, {"seed": 379, "chains": chains, "warmup": warmup, "draws": kept,
                           **({"nuts": NUTS} if optimizer == "nuts" else {})})
        bundle = self.work / f"{name}.bundle"
        held = ["--held-request", str(exported["held"])] if exported["held"] else []
        seconds = self.mantra(["fit", str(exported["model"]), str(self.events), "--optimizer", optimizer,
                               "--population-objective", "bayesian-joint-continuous",
                               "--population-prior", str(exported["prior"]), "--sampling-request", str(rules),
                               *held, "--bundle", str(bundle), "--overwrite"])
        stage = bundle / "stage-result.json"
        sample = read_json(stage)["payload"]["result"]
        lines = (bundle / "posterior-draws.ndjson").read_text().splitlines()
        header = json.loads(lines[0])["stream_header"]
        index = {name_: j for j, name_ in enumerate(header["parameters"])}
        draws = np.array([json.loads(line)["population"] for line in lines[1:]])
        by_pair = {pair: draws[:, index[parameter]] for parameter, pair in exported["coefficients"].items()}
        counts = sample["counts"]
        arm = {"kind": "posterior", "optimizer": optimizer, "nuisance": nuisance, "seconds": seconds,
               "draws": int(draws.shape[0]), "qualified": sample["qualification"]["qualified"],
               "unqualified_reasons": len(sample["qualification"].get("reasons", [])),
               "divergences": counts.get("divergences", 0),
               "failed": counts.get("failed_transitions", 0) + counts.get("failed_proposals", 0),
               "smallest_bulk_ess": min((c["ess_bulk"] for c in sample["coordinates"] + sample.get("auxiliary", [])
                                         if c.get("ess_bulk") is not None), default=None),
               "largest_r_hat": max((c["r_hat"] for c in sample["coordinates"] + sample.get("auxiliary", [])
                                     if c.get("r_hat") is not None), default=None),
               "hyperparameters": {a["name"]: {"mean": a["mean"], "q05": a["q05"], "q95": a["q95"]}
                                   for a in sample.get("auxiliary", [])
                                   if not a["name"].startswith(("ln_lambda[", "ln_tau2["))},
               "estimates": {pair: summary_of(values) for pair, values in by_pair.items()},
               "focus_draws": self.keep_draws(by_pair)}
        self.out["arms"][name] = arm
        # The decision leaf, on the same draws: its selected set is the summaries'.
        decision_request = self.write_request(f"{name}.decide", export={
            "prior": prior, "nuisance": nuisance, "coefficient_scale": "per_unit"},
            decision={"level": 0.95, "contrast_quantiles": [0.05, 0.95]})
        target = self.work / f"{name}.decision.json"
        self.mantra(["postre", "decide", *self.common, "--request", str(decision_request),
                     "--posterior-sample", str(stage), "--export", str(exported["record"]),
                     "--exported-model", str(exported["model"]), "--output", str(target)], threads=False)
        arm["decision_selected"] = sorted(read_json(target)["selected_groups"])
        if nuisance == "free":
            arm["lpd"] = self.lpd(name, exported["model"], "--posterior-sample", stage)
        return arm

    def bank_reference(self, name, prior):
        chains, warmup, kept = self.spec["chains"]
        request = self.write_request(name, projpred={
            "reference": {"kind": "shrinkage", "prior": prior, "chains": chains, "warmup": warmup,
                          "samples_per_chain": kept},
            "seed": 5, "fold_seed": 9, "draws": chains * kept, "retain_reference_draws": True,
            "reference_only": True})
        target = self.work / f"{name}.json"
        seconds = self.mantra(["postre", "projpred", *self.on_bank, "--request", str(request),
                               "--output", str(target)])
        report = read_json(target)
        reference = report["reference"]
        if "retained" not in reference:
            raise RuntimeError("; ".join(reference.get("unqualified_because", [])) or "the reference kept no draw")
        retained = reference["retained"]
        draws = np.array(retained["draws"])
        by_pair = {label.split(":")[0]: draws[:, j] for j, label in enumerate(reference["labels"])}
        diagnostics = reference["diagnostics"] + reference.get("hyperparameters", [])
        self.out["arms"][name] = {
            "kind": "posterior", "optimizer": "nuts", "nuisance": "bank", "seconds": seconds,
            "draws": int(draws.shape[0]), "qualified": reference["qualified"],
            "unqualified_reasons": len(reference.get("unqualified_because", [])),
            "divergences": reference.get("divergences", 0),
            "draws_out_of_support": reference.get("draws_out_of_support", 0),
            "redraw_rounds": len(report.get("redraws", [])),
            "smallest_bulk_ess": min((d["ess_bulk"] for d in diagnostics if d.get("ess_bulk") is not None),
                                     default=None),
            "largest_r_hat": max((d["r_hat"] for d in diagnostics if d.get("r_hat") is not None), default=None),
            "hyperparameters": {h["label"]: {"mean": h["mean"]} for h in reference.get("hyperparameters", [])
                                if not h["label"].startswith(("ln_lambda[", "ln_tau2["))},
            "estimates": {pair: summary_of(values) for pair, values in by_pair.items()},
            "focus_draws": self.keep_draws(by_pair)}

    # -- estimator arms ---------------------------------------------------------------------------

    def refit(self, name, groups):
        """The unpenalized `LaplaceContinuous` fit of a structure, with its uncertainty and its
        held-out density: (estimates by relationship, fit path, model path)."""
        if not groups:
            return {}, self.fit, self.model, read_json(self.fit)
        exported = self.export(f"{name}.refit", RHS, "free", groups=None if groups == "all" else groups)
        target = self.work / f"{name}.refit.fit.json"
        self.mantra(["fit", str(exported["model"]), str(self.events), "--output", str(target),
                     "--max-iterations", "1000"])
        report = read_json(target)
        if not report["converged"]:
            raise RuntimeError(f"the fit of {name}'s structure did not converge in 1000 iterations")
        summaries = {s["descriptor"]["parameter"]: s["natural"]
                     for s in (report.get("uncertainty") or {}).get("parameter_summaries", [])}
        values = {p["id"]: p["value"] for p in report["model"]["parameters"]}
        estimates = {}
        for parameter, pair in exported["coefficients"].items():
            natural = summaries.get(parameter)
            estimates[pair] = normal_law(values[parameter], natural["standard_deviation"] if natural else None)
        return estimates, target, exported["model"], report

    def exact_ffem(self):
        estimates, fit, model, report = self.refit("exact_ffem", "all")
        self.out["arms"]["exact_ffem"] = {
            "kind": "sampling_law", "converged": report.get("converged"),
            "uncertainty_unavailable": report.get("uncertainty_unavailable"),
            "estimates": estimates, "lpd": self.lpd("exact_ffem", model, "--fit-result", fit)}

    def bank_ffem(self):
        request = self.write_request("bank_ffem", full_model={})
        target = self.work / "bank_ffem.json"
        seconds = self.mantra(["postre", "full-model", *self.on_bank, "--request", str(request),
                               "--output", str(target)])
        report = read_json(target)
        self.out["arms"]["bank_ffem"] = {
            "kind": "sampling_law", "seconds": seconds, "redraw_rounds": len(report.get("redraws", [])),
            "estimates": {g["group"]: {"estimate": c["estimate"], "sd": c["standard_error"], "lower": c["lower"],
                                       "upper": c["upper"],
                                       "selected": bool(c["lower"] > 0.0 or c["upper"] < 0.0)}
                          for g in report["groups"] for c in g["coefficients"]}}

    def frem_effects(self, subsets):
        names = common.covariates(self.count)
        everything = next(s for s in subsets if s["kind"] == ("all" if len(names) > 1 else "marginal"))
        out = {}
        for effect, (parameter, _) in zip(everything["effects"], PARAMETERS):
            for covariate, c in zip(everything["subset"], effect["coefficients"]):
                out[f"{parameter}~{covariate}"] = normal_law(c["estimate"], c.get("standard_error"))
        return out

    def frem_section(self):
        return {"covariates": [{"covariate": c, "transform": {"kind": "identity", "reference": 0.0}}
                               for c in common.covariates(self.count)]}

    def bank_frem(self):
        request = self.write_request("bank_frem", frem=self.frem_section())
        target = self.work / "bank_frem.json"
        seconds = self.mantra(["postre", "frem", *self.on_bank, "--request", str(request), "--output", str(target)])
        self.out["arms"]["bank_frem"] = {"kind": "sampling_law", "seconds": seconds,
                                         "estimates": self.frem_effects(read_json(target)["subsets"])}

    def native_frem(self):
        w = self.work
        construction, package, fit, report = (w / "frem.request.json", w / "frem.model.json", w / "frem.fit.json",
                                              w / "frem.report.json")
        write_json(construction, {"schema_version": "mantra.frem-construction-request/v1alpha1",
                                  "covariates": self.frem_section()["covariates"]})
        seconds = self.mantra(["frem", "construct", str(self.model), str(self.events), "--request", str(construction),
                               "--package", str(package), "--overwrite"], threads=False)
        seconds += self.mantra(["fit", str(package), str(self.events), "--output", str(fit),
                                "--max-iterations", "1000"])
        if not read_json(fit)["converged"]:
            raise RuntimeError("the FREM fit did not converge in 1000 iterations")
        seconds += self.mantra(["frem", "report", str(package), str(self.events), "--fit-result", str(fit),
                                "--output", str(report)], threads=False)
        self.out["arms"]["native_frem"] = {"kind": "sampling_law", "seconds": seconds,
                                           "estimates": self.frem_effects(read_json(report)["subsets"])}

    # -- selection arms ---------------------------------------------------------------------------

    def selected_arm(self, name, selected, seconds, extra=None):
        """Select, then estimate: the selected structure refitted with no penalty."""
        estimates, fit, model, report = self.refit(name, sorted(selected))
        arm = {"kind": "post_selection", "seconds": seconds, "selected": sorted(selected),
               "refit_converged": report.get("converged"),
               "estimates": {pair: (estimates.get(pair) or {"estimate": 0.0, "selected": False})
                             for pair in self.pairs},
               "lpd": self.lpd(name, model, "--fit-result", fit)}
        for pair in selected:
            arm["estimates"][pair]["selected"] = True
        arm.update(extra or {})
        self.out["arms"][name] = arm

    def scm_plus(self):
        request = self.write_request("scm_plus", stepwise={"forward_alpha": 0.05, "backward_alpha": 0.01,
                                                           "scm_plus": {}})
        target = self.work / "scm_plus.json"
        seconds = self.mantra(["postre", "stepwise", *self.on_bank, "--request", str(request),
                               "--output", str(target)])
        report = read_json(target)
        if report.get("failure"):
            raise RuntimeError(report["failure"])
        self.selected_arm("scm_plus", report["selected_groups"], seconds, {"structure_fits": report.get("fits")})

    def scm_plus_exact(self):
        request = self.write_request("scm_plus_exact", stepwise={"forward_alpha": 0.05, "backward_alpha": 0.01,
                                                                 "scm_plus": {}})
        target = self.work / "scm_plus_exact.json"
        seconds = self.mantra(["postre", "stepwise", *self.common, "--request", str(request), "--exact",
                               "--output", str(target)])
        report = read_json(target)
        if report.get("failure"):
            raise RuntimeError(report["failure"])
        self.selected_arm("scm_plus_exact", report["selected_groups"], seconds,
                          {"structure_fits": report.get("fits")})

    def cossac(self):
        request, target = self.work / "cossac.request.json", self.work / "cossac.json"
        write_json(request, {"schema_version": "mantra.covariate-search-request/v1alpha1",
                             "candidates": {"groups": common.candidate_groups(self.count)},
                             "backend": {"estimator": "laplace"}, "search": {"method": "cossac", "seed": 365, "max_iterations": 1000}})
        seconds = self.mantra(["search-covariates", *self.common, "--request", str(request),
                               "--output", str(target)])
        report = read_json(target)
        if report.get("failure"):
            raise RuntimeError(report["failure"])
        self.selected_arm("cossac", report["selected_groups"], seconds, {"structure_fits": report.get("fits")})

    def lasso(self):
        request = self.write_request("lasso", lasso={"folds": 5, "fold_seed": 9, "rule": "one_se"})
        target = self.work / "lasso.json"
        seconds = self.mantra(["postre", "lasso", *self.common, "--request", str(request), "--exact",
                               "--output", str(target)])
        report = read_json(target)
        if report.get("failure"):
            raise RuntimeError(report["failure"])
        chosen = report["lambda_chosen"]
        at = min((e for e in report["path"] if "point" in e), key=lambda e: abs(e["lambda"] - chosen))["point"]
        # The same penalty through the catalog optimizer (issue #368), on the full model.
        exported = self.export("lasso.catalog", RHS, "free")
        pair_of = exported["coefficients"]
        parameter_of = {pair: parameter for parameter, pair in pair_of.items()}
        labels = [label.split(":")[0] for label in report["coefficient_labels"]]
        units = {parameter_of[pair]: unit for pair, unit in zip(labels, report["units"]) if unit != 1.0}
        penalty = self.work / "lasso.group-lasso-request.json"
        write_json(penalty, {"groups": [{"id": pair, "parameters": [parameter], "weight": 1.0}
                                        for parameter, pair in pair_of.items()],
                             "lambda": chosen, "units": units})
        fit = self.work / "lasso.catalog.fit.json"
        catalog_seconds = self.mantra(["fit", str(exported["model"]), str(self.events), "--optimizer", "group-lasso",
                                       "--group-lasso-request", str(penalty), "--output", str(fit)])
        result = read_json(fit)
        record = result["group_lasso"]
        values = {p["id"]: p["value"] for p in result["model"]["parameters"]}
        difference = max(abs(values[parameter_of[pair]] - c) for pair, c in zip(labels, at["coefficients"]))
        self.selected_arm("lasso", report["selected_groups"], seconds, {
            "lambda": chosen, "path_failures": sum(1 for e in report["path"] if "failure" in e or e.get("held_out_failures")),
            "catalog": {"seconds": catalog_seconds, "converged": result["converged"],
                        "objective": record["objective"], "likelihood": record["components"]["likelihood"],
                        "penalty": record["components"]["penalty"], "kkt_residual": record["kkt_residual"],
                        "selected": sorted(g["id"] for g in record["groups"] if not g["zeroed"]),
                        "uncertainty_unavailable": bool(result.get("uncertainty_unavailable")),
                        "path_likelihood": at["value"], "path_penalty": at["penalty"],
                        "path_selected": sorted(at["active_groups"]),
                        "largest_coefficient_difference": difference}})

    # -- the replicate ----------------------------------------------------------------------------

    def run(self):
        try:
            self.inputs()
        except RuntimeError as error:
            self.out["failures"]["inputs"] = str(error)[-500:]
            return self.out
        self.attempt("direct_rhs", lambda: self.direct("direct_rhs", RHS, "nuts", "free"))
        self.attempt("direct_bgl", lambda: self.direct("direct_bgl", BGL, "nuts", "free"))
        self.attempt("direct_rhs_gibbs", lambda: self.direct("direct_rhs_gibbs", RHS, "metropolis-gibbs", "free"))
        self.attempt("direct_bgl_gibbs", lambda: self.direct("direct_bgl_gibbs", BGL, "metropolis-gibbs", "free"))
        self.attempt("direct_rhs_matched",
                     lambda: self.direct("direct_rhs_matched", RHS, "metropolis-gibbs", "held_as_bank"))
        self.attempt("bank_rhs", lambda: self.bank_reference("bank_rhs", RHS))
        self.attempt("bank_bgl", lambda: self.bank_reference("bank_bgl", BGL))
        self.attempt("exact_ffem", self.exact_ffem)
        self.attempt("bank_ffem", self.bank_ffem)
        self.attempt("bank_frem", self.bank_frem)
        self.attempt("native_frem", self.native_frem)
        self.attempt("scm_plus", self.scm_plus)
        self.attempt("scm_plus_exact", self.scm_plus_exact)
        self.attempt("cossac", self.cossac)
        self.attempt("lasso", self.lasso)
        return self.out


def metrics(rows, effects, arm):
    """The paper's metrics for one arm of one cell, over its replicates (Figure 5): bias and
    mean-square error of the estimate, Type 1 and Type 2 error of the selection, Type S and Type M
    error of what it selected, and its 95% interval's coverage. A replicate in which the arm
    failed is counted as failed and enters none of the averages."""
    ran = [r for r in rows if arm in r["arms"] and "estimates" in r["arms"][arm]]
    skipped = sum(1 for r in rows if arm in r["skipped"])
    entry = {"arm": arm, "kind": KIND.get(arm), "planned": len(rows), "failed": len(rows) - len(ran) - skipped,
             "skipped": skipped}
    errors, zero_selected, zero_total, nonzero_missed, nonzero_total = [], 0, 0, 0, 0
    wrong_sign, selected_nonzero, exaggeration = 0, 0, []
    covered = {"0": [0, 0], **{str(size): [0, 0] for size in common.SIZES}}
    for r in ran:
        for pair, truth in effects.items():
            e = r["arms"][arm]["estimates"].get(pair)
            if e is None:
                continue
            errors.append(e["estimate"] - truth["effect"])
            if e.get("selected") is not None:
                if truth["effect"] == 0.0:
                    zero_total += 1
                    zero_selected += e["selected"]
                else:
                    nonzero_total += 1
                    nonzero_missed += not e["selected"]
                    if e["selected"]:
                        selected_nonzero += 1
                        wrong_sign += np.sign(e["estimate"]) != np.sign(truth["effect"])
                        exaggeration.append(abs(e["estimate"]) / abs(truth["effect"]))
            if e.get("lower") is not None:
                key = "0" if truth["effect"] == 0.0 else str(truth["size"])
                covered[key][1] += 1
                covered[key][0] += e["lower"] <= truth["effect"] <= e["upper"]
    ratio = lambda a, b: (a / b if b else None)  # noqa: E731
    entry.update({
        "bias": float(np.mean(errors)) if errors else None,
        "mse": float(np.mean(np.square(errors))) if errors else None,
        "type_1": ratio(zero_selected, zero_total), "type_2": ratio(nonzero_missed, nonzero_total),
        "type_s": ratio(int(wrong_sign), selected_nonzero),
        "type_m": float(np.mean(exaggeration)) if exaggeration else None,
        "coverage": {key: {"covered": int(c), "intervals": n, "share": ratio(int(c), n)}
                     for key, (c, n) in covered.items()},
        "relationships": {"zero": zero_total, "nonzero": nonzero_total},
    })
    scored = [r["arms"][arm]["lpd"] for r in ran if r["arms"][arm].get("lpd")]
    null = [r["arms"]["null"]["lpd"] for r in ran if r["arms"][arm].get("lpd")]
    gains = [a["value"] - b["value"] for a, b in zip(scored, null) if a["value"] is not None and b["value"] is not None]
    entry["lpd_gain_over_null"] = {"replicates": len(gains), "mean": float(np.mean(gains)) if gains else None,
                                   "unqualified": sum(1 for a in scored if not a["qualified"])}
    seconds = [r["arms"][arm]["seconds"] for r in ran if r["arms"][arm].get("seconds") is not None]
    entry["median_seconds"] = float(np.median(seconds)) if seconds else None
    if KIND.get(arm) == "posterior":
        entry["unqualified"] = sum(1 for r in ran if not r["arms"][arm]["qualified"])
        entry["divergences"] = sum(r["arms"][arm].get("divergences") or 0 for r in ran)
    return entry


PAIRS = [("bank_rhs", "direct_rhs_matched"), ("bank_rhs", "direct_rhs_gibbs"), ("bank_bgl", "direct_bgl_gibbs"),
         ("direct_rhs", "direct_rhs_gibbs"), ("direct_bgl", "direct_bgl_gibbs")]


def paired(rows):
    """Two posteriors of the same relationships, side by side: the bank's beside the direct one
    with the bank's nuisance held and beside the direct one with everything free, and NUTS beside
    Gibbs. Per pair of arms and replicate: the difference of posterior means in units of the
    second arm's posterior standard deviation, the ratio of standard deviations, and how many
    relationships the two select alike."""
    out = []
    for r in rows:
        arms = r["arms"]
        for first, second in PAIRS:
            if first not in arms or second not in arms:
                continue
            z, ratio, agree = [], [], 0
            for pair, e in arms[second]["estimates"].items():
                b = arms[first]["estimates"].get(pair)
                if b is None or not e["sd"] > 0.0:
                    continue
                z.append((b["estimate"] - e["estimate"]) / e["sd"])
                ratio.append(b["sd"] / e["sd"])
                agree += b["selected"] == e["selected"]
            out.append({"cell": r["cell"], "replicate": r["replicate"], "arm": first, "against": second,
                        "relationships": len(z), "largest_abs_z": float(np.max(np.abs(z))) if z else None,
                        "median_abs_z": float(np.median(np.abs(z))) if z else None,
                        "median_sd_ratio": float(np.median(ratio)) if ratio else None,
                        "same_selection": agree,
                        "both_qualified": bool(arms[first]["qualified"] and arms[second]["qualified"])})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    spec = tier(args.mode, root)
    layer = root / LAYER
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    threads = max(1, (os.cpu_count() or 2) // args.workers)
    grid = cells_of(spec)
    jobs = [(cell, k) for cell in grid for k in range(cell["replicates"])]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda job: Replicate(root, args.mode, spec, job[0], job[1], threads).run(), jobs))
    cells = []
    for cell in grid:
        seed = SEED + 1000 * int(round(100 * cell["share_nonzero"]))
        effects = common.truth(seed, spec["covariates"], cell["share_nonzero"], cell["effect_scale"])
        mine = [r for r in rows if r["cell"] == cell["cell"]]
        cells.append({**cell, "truth": effects,
                      "metrics": [metrics(mine, effects, arm) for arm in ARMS],
                      "failures": sorted({f"{arm}: {why}" for r in mine for arm, why in r["failures"].items()})})
    report = {
        "issues": [379, 368], "mode": args.mode,
        "design": {"parameters": [p for p, _ in PARAMETERS], "covariates": spec["covariates"],
                   "blocks": common.blocks(spec["covariates"]), "sizes": common.SIZES,
                   "effect_scales": sorted({cell["effect_scale"] for cell in grid}), "truth": common.TRUTH,
                   "dose": common.DOSE, "infusion_hours": common.DURATION, "times": common.TIMES,
                   "test_subjects": spec["test"], "replicates": spec["replicates"],
                   "bank_draws": spec["bank_draws"],
                   "chains": dict(zip(("chains", "warmup", "kept"), spec["chains"])),
                   "nuts": NUTS,
                   "held_out": {"effect_draws": spec["effect_draws"], "thin": spec["lpd_thin"]}},
        "priors": {"regularized_horseshoe": RHS, "bayesian_group_lasso": BGL},
        "arms": {arm: KIND[arm] for arm in ARMS},
        "cells": cells, "paired": paired(rows), "replicates": rows,
        "versions": {"numpy": np.__version__},
    }
    if args.mode == "full":
        import evidence_provenance
        evidence_provenance.stamp(report, root)
        report["protocol_sha256"] = hashlib.sha256((layer / "protocol.json").read_bytes()).hexdigest()
    if args.mode == "pilot":
        path = root / "target/covariates_bayesian" / f"pilot_{'_'.join(cell['cell'] for cell in grid)}.json"
    else:
        path = evidence_tier.report_path(layer / "reports", "study", args.mode)
    write_json(path, report)
    print(f"wrote {path.relative_to(root)}")
    for cell in cells:
        for failure in cell["failures"]:
            print(f"{cell['cell']}: {failure}", file=sys.stderr)


if __name__ == "__main__":
    main()
