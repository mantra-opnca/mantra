"""The issue #338 follow-ups of the causal exposure-response study, against interventional truth.

Five arms, each a replicate study on the independent data-generating process (`causal_er_dgp.py`
with a log-normal dose multiplier; `causal_er_joint_dgp.py` for the continuous-time arm), each
with its independent estimator and the plausible wrong implementation beside it
(`causal_er_followups_oracle.py`):

* `dynamic`: two exposure rules and two dose rules on the biomarker, MANTRA's dynamic regimes
  against the process's own regime arms; the oracle's rule read after the draw, and read before it.
* `competing`: a competing event with its cause-specific hazard, the total effect and the
  controlled direct effect against the process's cumulative incidences; the oracle, and a hazard
  blind to the competing event.
* `censoring`: dropout that depends on the biomarker (missing at random) and dropout that depends
  on the next interval's event (not at random): stabilized censoring weights, the unweighted
  estimate, and the declared tipping-point range.
* `doubly_robust`: `LongitudinalAipw` and `LongitudinalTmle` over binned levels and shifts, with
  a correct and a misspecified outcome regression, against the process's binned and shifted arms;
  the oracle's AIPW, TMLE and the plain plug-in.
* `joint`: the continuous-time joint PK-biomarker-event process. Under a weak PK design, the joint
  route against the two-step plug-in; under a rich design, the discrete-time estimate on grids of
  width 1, 1/2 and 1/4 against the joint route and the truth. The oracle re-integrates the fitted
  joint model independently, and a typical-subject mutant ignores the latent.

Writes `validation/causal_er/followups/reports/study[_smoke].json`.

    uv run python3 validation/scripts/causal_er_followups_evidence.py . --mode smoke|full [--arms a,b]
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_fixtures as fixtures  # noqa: E402
import causal_er_followups_oracle as oracle  # noqa: E402
import causal_er_joint_dgp as joint  # noqa: E402
import causal_er_models as models  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

SEED = 338
ARMS = ("dynamic", "competing", "censoring", "doubly_robust", "joint")
TIERS = {
    "smoke": {"reference": 4000, "replicates": 2, "subjects": 100, "draws": 10, "workers": 4,
              "joint_replicates": 1, "joint_subjects": 60, "doubly_robust_subjects": 200},
    "full": {"reference": 25000, "replicates": 40, "subjects": 200, "draws": 10, "workers": 4,
             "joint_replicates": 6, "joint_subjects": 200, "doubly_robust_subjects": 500},
}
PARAM = dict(dgp.SCENARIOS["dose"], dose_lsd=0.4)
# The doubly robust arm's process: the natural dose titrated on the biomarker with a normal
# multiplier (no binary interruption), so the exposure's conditional law given the history is
# unimodal and the declared proportional-normal exposure density is near-correct; and little
# between-subject clearance variation, because a latent clearance drives every interval's natural
# exposure and so confounds a shift of the natural exposures (sequential exchangeability given the
# measured history fails for a regime defined on the natural values), which the dose-mediated
# process's binary interruptions do not do to a set exposure; one dose arm, so the exposure's
# conditional spread is one number and the additive-normal exposure density holds; a wide
# multiplier, so the shift is about half the exposure's conditional standard deviation (the
# density ratios of a shift regime compound over the ten intervals as `exp(delta^2 / sd^2)` per
# interval in mean square); a stronger exposure effect, so that shift still moves the risk; a
# steady-state loading dose, so the first interval's exposure is distributed like the later
# intervals' and a binned regime has support there; and a dose scaled so the exposure's median
# (about 1.3) lies between the binned levels 1.0 and 1.5, whose bins (half-width 0.6) each hold the
# bulk of the exposures. The binned regimes stay positivity-hungry: "always within the bin" over ten
# intervals is a product of ten in-bin probabilities, and the lower bin's influence curve is wide.
DR_PARAM = dict(PARAM, dose_mode="titration", dose_b=0.4, dose_sd=0.45, dose_floor=0.1, loading="steady_state", a_low=14.5,
                b0_lsd=0.1, cl0_lsd=0.05, v0_lsd=0.05, a_frac=1.0, alpha_e=0.5)
BIN_HALF_WIDTH = 0.6
COMPETING_PARAM = dict(PARAM, comp_0=-3.0, comp_b=2.0)
LEVELS = list(dgp.EXPOSURE_LEVELS)
JOINT_MAX_ITERATIONS = 100
DR_LEVELS = (1.0, 1.5)
SHIFTS = (("up", 0.1), ("down", -0.1))
TIPPING = (-2.0, -1.0, 0.0, 1.0, 2.0)
MNAR_SHIFT = 1.5


def grids(width=1.0, horizon=dgp.N_INTERVALS):
    n = int(round(horizon / width))
    return [{"id": f"w{width:g}", "boundaries": [i * width for i in range(n + 1)]}]


def run(argv):
    done = subprocess.run(argv, capture_output=True, text=True)
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        return False, lines[-1] if lines else "no message"
    return True, None


def run_mantra(binary, package, trial_doc, request_docs, workdir, intervention=None, threads=2, max_iterations=None):
    """`mantra fit` once, then `mantra causal-er` per request; the reports, or the stage that failed."""
    workdir = Path(workdir)
    model = workdir / "model.json"
    events = workdir / "events.json"
    fit = workdir / "fit.json"
    model.write_bytes(json.dumps(package).encode())
    events.write_bytes(json.dumps(trial_doc).encode())
    if intervention is not None:
        (workdir / "intervention.model.json").write_bytes(json.dumps(intervention).encode())
    command = [binary, "fit", str(model), str(events), "--threads", str(threads), "--output", str(fit)]
    if max_iterations is not None:
        command += ["--max-iterations", str(max_iterations)]
    ok, reason = run(command)
    if not ok:
        return None, None, {"stage": "pop_pk_fit", "reason": reason}
    reports, failures = {}, {}
    for name, request in request_docs.items():
        req = workdir / f"{name}.request.json"
        out = workdir / f"{name}.report.json"
        req.write_bytes(json.dumps(request).encode())
        ok, reason = run([binary, "causal-er", str(model), str(events), str(req), "--fit", str(fit),
                          "--threads", str(threads), "--output", str(out)])
        if ok:
            reports[name] = json.loads(out.read_text())
        else:
            failures[name] = {"stage": f"causal_er[{name}]", "reason": reason}
    return reports, json.loads(fit.read_text()), failures


def curve_at_horizon(report):
    return {(c["regime"] if c.get("regime") is not None else str(c["level"])): c["acerc"]
            for c in report["grids"][0]["curve"]}


def truth_at_horizon(pop):
    return {str(k): float(v[-1]) for k, v in dgp.truth(pop).items()}


def with_rows(request):
    request["outputs"] = {"person_interval_rows": True}
    return request


# --- the discrete-time arms ------------------------------------------------------------------


def dynamic_replicate(binary, reference, n, index, draws):
    rng = np.random.default_rng([SEED, 1, index])
    trial = dgp.sample_trial(reference, n, rng)
    truth = truth_at_horizon(trial)
    doc = dgp.events_document(trial)
    reqs = {
        "exposure_rules": with_rows(requests.dynamic_request(
            "dose", fixtures.EXPOSURE_RULES, contrasts=(("e2_hold", "e2_step"),), draws=draws, seed=1000 + index)),
        "dose_rules": requests.dynamic_request(
            "dose", fixtures.DOSE_RULES, contrasts=(("dose_hold", "dose_half"),), draws=draws, seed=1000 + index),
    }
    with tempfile.TemporaryDirectory(prefix="causal_er_dyn_") as workdir:
        reports, _, failures = run_mantra(binary, models.model_package("dose"), doc, reqs, workdir)
    out = {"index": index, "truth": truth, "failures": failures}
    if reports is None:
        return out
    out["mantra"] = {}
    for name, report in reports.items():
        out["mantra"].update(curve_at_horizon(report))
        out.setdefault("fired", {}).update({r["regime"]: r["rule_fired"] for r in report["grids"][0]["regimes"]})
    if "exposure_rules" in reports:
        t = oracle.table(reports["exposure_rules"]["grids"][0]["rows"])
        try:
            g = oracle.dynamic_gformula(t, fixtures.EXPOSURE_RULES, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 1, index, 1]))
            out["oracle"] = {k: v[-1] for k, v in g["curves"].items()}
            lagged = oracle.dynamic_gformula(t, fixtures.EXPOSURE_RULES, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 1, index, 1]), lagged=True)
            out["mutant_rule_before_draw"] = {k: v[-1] for k, v in lagged["curves"].items()}
        except Exception as error:  # noqa: BLE001
            out["oracle_failure"] = repr(error)
    return out


def competing_replicate(binary, reference, n, index, draws):
    rng = np.random.default_rng([SEED, 2, index])
    trial = dgp.sample_trial(reference, n, rng)
    competing = dgp.truth_competing(trial)
    out = {"index": index,
           "truth": {k: {"total_effect": v["total_effect"][-1], "competing": v["competing"][-1],
                         "cde": v["controlled_direct_effect"][-1]} for k, v in competing.items()}}
    doc = dgp.events_document(trial)
    reqs = {
        "total": with_rows(requests.competing_request("dose", draws=draws, seed=1000 + index)),
        "cde": requests.competing_request("dose", estimand="controlled_direct_effect", draws=draws, seed=1000 + index),
        "blind": requests.request("dose", draws=draws, seed=1000 + index),
    }
    with tempfile.TemporaryDirectory(prefix="causal_er_comp_") as workdir:
        reports, _, failures = run_mantra(binary, models.model_package("dose"), doc, reqs, workdir)
    out["failures"] = failures
    if reports is None:
        return out
    out["mantra"] = {}
    if "total" in reports:
        out["mantra"]["total_effect"] = curve_at_horizon(reports["total"])
        out["mantra"]["competing"] = {str(c["level"]): c["competing_cumulative_incidence"][-1]
                                      for c in reports["total"]["grids"][0]["curve"]}
        out["competing_events"] = reports["total"]["grids"][0]["table"]["competing_events"]
    if "cde" in reports:
        out["mantra"]["cde"] = curve_at_horizon(reports["cde"])
    if "blind" in reports:
        out["mantra"]["blind"] = curve_at_horizon(reports["blind"])
    if "total" in reports:
        t = oracle.table(reports["total"]["grids"][0]["rows"])
        try:
            g = oracle.competing_gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 2, index, 1]))
            out["oracle"] = {str(e): {k: v[-1] for k, v in g[e].items()} for e in LEVELS}
            blind = oracle.competing_gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 2, index, 1]), blind=True)
            out["mutant_blind"] = {str(e): blind[e]["total_effect"][-1] for e in LEVELS}
        except Exception as error:  # noqa: BLE001
            out["oracle_failure"] = repr(error)
    return out


def dropout(trial, rng, shift):
    """Follow-up lengths under dropout after interval i with log-odds `-2.5 + 1.5 (1 - B_i) + shift
    * R_{i+1}`: `shift = 0` is missing at random given the biomarker."""
    b = trial.biomarker[0]
    n, k = b.shape
    next_event = np.zeros_like(b)
    next_event[:, :-1] = trial.event[0][:, 1:]
    p = 1.0 / (1.0 + np.exp(-(-2.5 + 1.5 * (1.0 - b) + shift * next_event)))
    leave = rng.random(b.shape) < p
    leave[:, 0] = False
    return np.where(leave.any(axis=1), leave.argmax(axis=1), k)


def censoring_replicate(binary, reference, n, index, draws):
    rng = np.random.default_rng([SEED, 3, index])
    trial = dgp.sample_trial(reference, n, rng)
    truth = truth_at_horizon(trial)
    out = {"index": index, "truth": truth, "mechanisms": {}}
    for mechanism, shift in (("mar", 0.0), ("mnar", MNAR_SHIFT)):
        follow = dropout(trial, np.random.default_rng([SEED, 3, index, mechanism == "mnar"]), shift)
        doc = dgp.events_document(trial, follow=follow)
        reqs = {
            "weighted": with_rows(requests.censoring_request("dose", log_odds_shifts=TIPPING, draws=draws, seed=1000 + index)),
            "unweighted": requests.request("dose", draws=draws, seed=1000 + index),
        }
        with tempfile.TemporaryDirectory(prefix="causal_er_cens_") as workdir:
            reports, _, failures = run_mantra(binary, models.model_package("dose"), doc, reqs, workdir)
        rec = {"failures": failures, "dropped": int(np.sum(follow < dgp.N_INTERVALS))}
        if reports is not None:
            if "weighted" in reports:
                grid = reports["weighted"]["grids"][0]
                rec["weighted"] = curve_at_horizon(reports["weighted"])
                rec["weights"] = grid["table"]["censoring_weights"]
                rec["tipping"] = {str(d["log_odds_shift"]): {str(a): v for a, v in d["acerc"]} for d in grid["dropout_sensitivity"]}
                t = oracle.table(grid["rows"])
                try:
                    o = oracle.ipcw_gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 3, index, 2]))
                    rec["oracle_weighted"] = {str(k): v for k, v in o.items()}
                    o = oracle.ipcw_gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, 3, index, 2]), weighted=False)
                    rec["oracle_unweighted"] = {str(k): v for k, v in o.items()}
                except Exception as error:  # noqa: BLE001
                    rec["oracle_failure"] = repr(error)
            if "unweighted" in reports:
                rec["unweighted"] = curve_at_horizon(reports["unweighted"])
        out["mechanisms"][mechanism] = rec
    return out


def doubly_robust_replicate(binary, reference, n, index, draws):
    rng = np.random.default_rng([SEED, 4, index])
    trial = dgp.sample_trial(reference, n, rng)
    truth = truth_at_horizon(trial)
    # The binned regimes' truth, keyed as the report keys the levels they centre on.
    truth = {"1.0": truth["bin1"], "1.5": truth["bin15"], "up": truth["up"], "down": truth["down"]}
    out = {"index": index, "truth": truth}
    doc = dgp.events_document(trial)
    common = dict(draws=draws, seed=1000 + index)
    reqs = {
        "aipw_bin": with_rows(requests.doubly_robust_request("dose", "aipw", BIN_HALF_WIDTH, levels=DR_LEVELS, contrasts=((1.0, 1.5),), **common)),
        "tmle_bin": requests.doubly_robust_request("dose", "tmle", BIN_HALF_WIDTH, levels=DR_LEVELS, contrasts=((1.0, 1.5),), **common),
        "tmle_bin_misspecified": requests.doubly_robust_request("dose", "tmle", BIN_HALF_WIDTH, levels=DR_LEVELS, with_biomarker=False, **common),
        "aipw_shift": requests.doubly_robust_request("dose", "aipw", "shift", shifts=SHIFTS, contrasts=(("down", "up"),), **common),
        "tmle_shift": requests.doubly_robust_request("dose", "tmle", "shift", shifts=SHIFTS, contrasts=(("down", "up"),), **common),
        "tmle_shift_crossfit": requests.doubly_robust_request("dose", "tmle", "shift", shifts=SHIFTS, cross_fitting=3, **common),
    }
    with tempfile.TemporaryDirectory(prefix="causal_er_dr_") as workdir:
        reports, _, failures = run_mantra(binary, models.model_package("dose"), doc, reqs, workdir)
    out["failures"] = failures
    if reports is None:
        return out
    out["mantra"] = {}
    out["ic_se"] = {}
    for name, report in reports.items():
        out["mantra"][name] = curve_at_horizon(report)
        out["ic_se"][name] = {(c["regime"] if c.get("regime") is not None else str(c["level"])): c["influence_curve"]["standard_error"]
                              for c in report["grids"][0]["curve"]}
        out.setdefault("truncations", {})[name] = report["grids"][0]["doubly_robust"]["truncations"]
    if "aipw_bin" in reports:
        t = oracle.table(reports["aipw_bin"]["grids"][0]["rows"])
        try:
            o = {}
            for estimator in ("aipw", "tmle", "plugin"):
                for q in ("correct", "misspecified"):
                    key = f"{estimator}_{q}"
                    o[key] = {}
                    for level in DR_LEVELS:
                        psi, se = oracle.ice(t, dgp.N_INTERVALS, {"kind": "bin", "lower": level - BIN_HALF_WIDTH, "upper": level + BIN_HALF_WIDTH},
                                             estimator=estimator, with_biomarker=q == "correct")
                        o[key][str(level)] = psi
                    for sid, delta in SHIFTS:
                        psi, se = oracle.ice(t, dgp.N_INTERVALS, {"kind": "shift", "delta": delta},
                                             estimator=estimator, with_biomarker=q == "correct")
                        o[key][sid] = psi
            out["oracle"] = o
        except Exception as error:  # noqa: BLE001
            out["oracle_failure"] = repr(error)
    return out


# --- the continuous-time arm -----------------------------------------------------------------


def fitted_joint_estimates(fit):
    model = fit["model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    iiv = model["random_effects"][0]
    k = iiv["effects"].index("ETA_B0")
    return {"B0": values["BPOP"], "KB": values["KB"], "IE50": values["IE50"], "H0": values["H0"],
            "BE": values["BE"], "BB": values["BB"], "omega_b0": iiv["covariance"][k][k],
            "CL": values["CL"], "V": values["V"]}


def pk_only(doc):
    """The joint document with the biomarker and event observations removed: the two-step route fits
    the popPK package alone, which declares only the concentration endpoint (`CP`); the biomarker
    stays as the series `B` and the event as the series `R`, which the discrete-time nuisance models
    read."""
    out = dict(doc)
    scored = ("observation", "censored_observation")
    out["records"] = [dict(r, endpoint="CP") if r.get("kind") in scored else r
                      for r in doc["records"] if r.get("kind") not in scored or r.get("endpoint") == "CONC"]
    return out


def joint_replicate(binary, n, index, draws, design="weak"):
    rng = np.random.default_rng([SEED, 5, index, design == "rich"])
    trial = joint.simulate(n, rng)
    truth = {str(k): v[-1] for k, v in joint.truth_curve(trial, 1.0).items()}
    out = {"index": index, "design": design, "truth": truth,
           "events": int(np.isfinite(trial.event_time).sum()), "subjects": n, "failures": {}}
    start = time.time()
    # The joint route on the unit-grid document.
    doc = joint.events_document(trial, design, 1.0)
    joint_request = requests.joint_request("intervention.model.json", levels=LEVELS, draws=draws, seed=1000 + index)
    with tempfile.TemporaryDirectory(prefix="causal_er_joint_") as workdir:
        reports, fit, failures = run_mantra(binary, models.joint_package(), doc, {"joint": joint_request}, workdir,
                                            intervention=models.joint_package(intervention=True), threads=4,
                                            max_iterations=JOINT_MAX_ITERATIONS)
        out["failures"].update(failures or {})
        if reports is None:
            out["failures"]["joint_fit"] = {"stage": "joint_fit", "reason": "the joint fit failed"}
        else:
            out["joint_converged"] = fit["converged"]
            out["joint_estimates"] = fitted_joint_estimates(fit)
            if "joint" in reports:
                out["joint"] = curve_at_horizon(reports["joint"])
                out["joint_mc_se"] = {str(c["level"]): c["mc_standard_error"] for c in reports["joint"]["grids"][0]["curve"]}
                try:
                    o = joint.joint_gformula(out["joint_estimates"], n, LEVELS, draws, np.random.default_rng([SEED, 5, index, 1]))
                    out["oracle_joint"] = {str(k): v[-1] for k, v in o.items()}
                    o = joint.joint_gformula(out["joint_estimates"], n, LEVELS, draws, np.random.default_rng([SEED, 5, index, 1]), ignore_latent=True)
                    out["mutant_typical_subject"] = {str(k): v[-1] for k, v in o.items()}
                except Exception as error:  # noqa: BLE001
                    out["oracle_failure"] = repr(error)
    out["joint_seconds"] = time.time() - start
    # The two-step discrete-time estimate: the weak design on the unit grid; the rich design on
    # every grid width.
    widths = joint.WIDTHS if design == "rich" else (1.0,)
    out["two_step"] = {}
    for width in widths:
        doc = pk_only(joint.events_document(trial, design, width))
        request = requests.request("dose", draws=draws, seed=1000 + index, grids=grids(width, joint.HORIZON))
        with tempfile.TemporaryDirectory(prefix="causal_er_joint2_") as workdir:
            reports, fit, failures = run_mantra(binary, models.model_package("dose"), doc, {"two_step": request}, workdir)
        rec = {"failures": failures}
        if reports and "two_step" in reports:
            rec["acerc"] = curve_at_horizon(reports["two_step"])
            rec["grid_intervals"] = len(reports["two_step"]["grids"][0]["boundaries"]) - 1
        out["two_step"][f"{width:g}"] = rec
    return out


# --- the study --------------------------------------------------------------------------------


def run_set(pool, fn, count, label):
    results = [f.result() for f in [pool.submit(fn, i) for i in range(count)]]
    ok = sum(not r.get("failures") for r in results)
    print(f"{label}: {ok}/{count} replicates without a failed stage", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of the arms")
    parser.add_argument("--binary", default=None)
    parser.add_argument("--joint-subjects", type=int, default=None, help="probe: override the tier's joint-arm subjects")
    parser.add_argument("--joint-replicates", type=int, default=None, help="probe: override the tier's joint-arm replicates")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = args.binary or str(root / "target/release/mantra")
    tier = dict(TIERS[args.mode])
    if args.joint_subjects is not None:
        tier["joint_subjects"] = args.joint_subjects
    if args.joint_replicates is not None:
        tier["joint_replicates"] = args.joint_replicates
    arms = [a for a in args.arms.split(",") if a]
    started = time.time()
    study = {"mode": args.mode, "tier": tier, "arms": {}, "parameters": {"discrete": PARAM, "competing": COMPETING_PARAM,
                                                                       "joint": joint.PARAM, "mnar_shift": MNAR_SHIFT,
                                                                       "shifts": dict(SHIFTS)}}
    draws, n = tier["draws"], tier["subjects"]
    with ThreadPoolExecutor(max_workers=tier["workers"]) as pool:
        if "dynamic" in arms:
            reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 1]), param=PARAM,
                                     interventions=(None, *LEVELS, *fixtures.EXPOSURE_RULES, *fixtures.DOSE_RULES))
            study["arms"]["dynamic"] = run_set(pool, lambda i: dynamic_replicate(binary, reference, n, i, draws),
                                               tier["replicates"], "dynamic")
        if "competing" in arms:
            reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 2]), param=COMPETING_PARAM)
            study["arms"]["competing"] = run_set(pool, lambda i: competing_replicate(binary, reference, n, i, draws),
                                                 tier["replicates"], "competing")
        if "censoring" in arms:
            reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 3]), param=PARAM)
            study["arms"]["censoring"] = run_set(pool, lambda i: censoring_replicate(binary, reference, n, i, draws),
                                                 tier["replicates"], "censoring")
        if "doubly_robust" in arms:
            reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 4]), param=DR_PARAM,
                                     interventions=(None, *LEVELS, *fixtures.SHIFTS, *fixtures.BINS))
            study["bin_misses"] = {str(dgp.arm_key(level)): float(reference.bin_misses[arm].mean())
                                   for arm, level in enumerate(reference.interventions) if dgp.arm_kind(level) == "bin"}
            study["arms"]["doubly_robust"] = run_set(pool, lambda i: doubly_robust_replicate(binary, reference, tier["doubly_robust_subjects"], i, draws),
                                                     tier["replicates"], "doubly_robust")
        if "joint" in arms:
            jn = tier["joint_subjects"]
            study["arms"]["joint"] = {
                "weak": run_set(pool, lambda i: joint_replicate(binary, jn, i, draws, "weak"), tier["joint_replicates"], "joint/weak"),
                "rich": run_set(pool, lambda i: joint_replicate(binary, jn, i, draws, "rich"), tier["joint_replicates"], "joint/rich"),
            }
    study["seconds"] = time.time() - started
    evidence_provenance.stamp(study, root)
    out = evidence_tier.report_path(root / "validation/causal_er/followups/reports", "study", args.mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(study, indent=1) + "\n").encode())
    print(f"wrote {out} in {study['seconds']:.0f} s")


if __name__ == "__main__":
    main()
