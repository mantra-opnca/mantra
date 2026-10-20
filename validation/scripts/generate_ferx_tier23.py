#!/usr/bin/env python3
"""Port FeRx structural-model fixtures (issue #23, Tiers 2-3) into MANTRA artifacts.

Needs a FeRx checkout at the pinned commit: FERX_CHECKOUT=/path generate_ferx_tier23.py REPO_ROOT.
Upstream .ferx files and data/*.csv are MIT (ferx-core LICENSE) and are copied verbatim; their SHA-256
goes into each mapping.json.

Tier 2, linear PK ladder: one_cpt_iv (bolus), one_cpt_infusion, two_cpt_iv, three_cpt_iv.
Tier 3, nonlinear and input models: mm_oral (Michaelis-Menten, generic_ode), oral_with_lagtime
(individual lag), two_cpt_oral_cov (covariates, five etas).
Upstream fixtures that cannot be ported exactly are listed in REJECTED and written to
validation/ferx/rejected_ports.json rather than approximated.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PIN = "4a9510fedd1b99a809cd037e2af4b9020a58a778"
root = Path(sys.argv[1])
ck = Path(os.environ["FERX_CHECKOUT"])
head = subprocess.run(["git", "-C", str(ck), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == PIN, f"FeRx checkout is at {head}, expected {PIN}"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
U = lambda s: {"symbol": s}  # noqa: E731
fx = lambda i: {"op": "fixed", "id": i}  # noqa: E731
ind = lambda i: {"op": "individual", "id": i}  # noqa: E731
st = lambda i: {"op": "state", "id": i}  # noqa: E731
mul = lambda *a: {"op": "multiply", "args": list(a)}  # noqa: E731
div = lambda n, d: {"op": "divide", "numerator": n, "denominator": d}  # noqa: E731
sub = lambda a, b: {"op": "subtract", "left": a, "right": b}  # noqa: E731
eta_exp = lambda e: {"op": "exp", "arg": {"op": "random_effect", "id": e}}  # noqa: E731


def lognormal(name, theta, eta, unit, extra=()):
    return {"id": f"{name}_i", "unit": U(unit), "expression": mul(fx(theta), *extra, eta_exp(eta))}


def typical(name, theta, unit):
    return {"id": f"{name}_i", "unit": U(unit), "expression": fx(theta)}


def cov_power(cov, ref, theta):
    return {"op": "pow", "base": div({"op": "covariate", "id": cov}, {"op": "constant", "value": ref}), "exponent": fx(theta)}


def endpoint(pred, additive):
    like = {"kind": "additive_normal", "sigma_add": "ADD_ERR"} if additive else {"kind": "proportional_normal", "sigma_prop": "PROP_ERR"}
    return [{"id": "DV", "component": "PK", "prediction": pred, "likelihood": like}]


def package(case, thetas, etas, omega, sigma, indiv, comp, pred, caps, additive=False, extra_random_effects=()):
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
        "id": f"ferx-{case}",
        "parameters": [{"id": n, "value": v, "unit": U(u), "domain": "positive", "role": "structural"} for n, v, u in thetas]
        + [{"id": "ADD_ERR" if additive else "PROP_ERR", "value": sigma, "unit": U("mg/L" if additive else "1"),
            "domain": "nonnegative", "role": "residual"}],
        "random_effects": [{"id": "IIV", "effects": etas, "covariance": omega}, *extra_random_effects],
        "individual_parameters": indiv, "components": [comp], "endpoints": endpoint(pred, additive)},
        "data_bindings": [], "capability_requirements": caps, "extensions": {}}


def mammillary(peripherals, dosing):
    return {"kind": "mammillary_linear", "id": "PK", "central_clearance": "CL_i", "central_volume": "V1_i",
            "peripherals": peripherals, "dosing": dosing}


def diag(vals):
    return [[v if i == j else 0.0 for j in range(len(vals))] for i, v in enumerate(vals)]


def events(csv_path, admin, covariates=(), cmt_is_dose=False, infusion=False, ss_pre_doses=0, endpoints_by_cmt=None):
    """Event document from a NONMEM-style CSV. Event semantics MANTRA's CSV binding rejects are written explicitly:
    ADDL/II -> explicit doses at t + j*II; EVID=4 -> a `reset` record (order 0) before the dose (order 1);
    SS=1 -> `ss_pre_doses` explicit doses at t - j*II (j = N..1) with every time shifted by N*II to stay non-negative
    (a transformed arm: a finite pre-history, not steady state itself)."""
    recs, row = [], 0
    seen_cov = {}
    rows = list(csv.DictReader(open(csv_path)))
    shift = 0.0
    if ss_pre_doses:
        iis = {float(r["II"]) for r in rows if r.get("SS") == "1"}
        assert len(iis) == 1, "one inter-dose interval expected"
        shift = ss_pre_doses * iis.pop()
    for r in rows:
        sid, t = r["ID"], float(r["TIME"]) + shift
        for c in covariates:
            if sid not in seen_cov.setdefault(c, set()):
                seen_cov[c].add(sid)
                recs.append({"subject": sid, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                             "value": float(r[c]), "covariate": c})
        if r["EVID"] in ("1", "4"):
            order = 0
            if r["EVID"] == "4":
                recs.append({"subject": sid, "time": t, "order": 0, "source_row": row, "kind": "reset"})
                order = 1
            rate = r.get("RATE", "0")
            d = {"subject": sid, "time": t, "order": order, "source_row": row, "kind": "dose",
                 "administration": admin, "amount": float(r["AMT"])}
            if infusion and rate not in ("0", ".", "") and float(rate) > 0:
                d.update(rate=float(rate), duration=float(r["AMT"]) / float(rate))
            else:
                assert rate in ("0", ".", ""), "RATE>0 only on infusion cases"
            times = [t]
            if r.get("ADDL") not in (None, "", "."):
                times += [t + j * float(r["II"]) for j in range(1, int(r["ADDL"]) + 1)]
            if r.get("SS") == "1":
                assert ss_pre_doses, "SS rows need ss_pre_doses"
                ii = float(r["II"])
                times = [t - j * ii for j in range(ss_pre_doses, 0, -1)] + times
            for tt in times:
                recs.append({**d, "time": tt})
        elif r.get("CENS") in ("1",):
            # CENS=1: DV carries the LLOQ; a left-censored record (never a missing or quantified one).
            recs.append({"subject": sid, "time": t, "order": None, "source_row": row, "kind": "censored_observation", "lloq": float(r["DV"])})
        else:
            if r["MDV"] == "1" or r["DV"] == ".":
                # MDV=1 observation row: a missing record state, kept (never dropped or turned into a zero).
                recs.append({"subject": sid, "time": t, "order": None, "source_row": row, "kind": "missing_observation"})
            else:
                rec = {"subject": sid, "time": t, "order": None, "source_row": row, "kind": "observation", "value": float(r["DV"])}
                if endpoints_by_cmt:
                    rec["endpoint"] = endpoints_by_cmt[r["CMT"]]
                recs.append(rec)
        row += 1
    # Same-time dose/observation ties follow FeRx's record-order rule (datareader.rs): an observation whose row comes
    # after a coincident dose row sees that dose (order after it); one listed only before it is a pre-dose trough
    # (order before it). MANTRA requires the order stated explicitly, so it is written here, never left ambiguous.
    for o in recs:
        if o["kind"] not in ("observation", "missing_observation", "censored_observation"):
            continue
        same = [d for d in recs if d["kind"] == "dose" and d["subject"] == o["subject"] and d["time"] == o["time"]]
        if not same:
            continue
        if any(d["source_row"] < o["source_row"] for d in same):
            o["order"] = 2
        else:
            o["order"] = -1
    doc = {"schema_version": "mantra.events/v1alpha5", "records": recs}
    if covariates:
        doc["units"] = {"time": "h", "amount": "mg", "concentration": "mg/L"}
        doc["covariates"] = [{"id": c, "value": {"type": "numeric", "unit": "1"}, "missingness": {"policy": "forbidden"}}
                             for c in covariates]
    return doc


def iov_blocks(c):
    """The occasion-level block for IOV cases: one kappa per occasion, a fresh draw at every dose (FeRx: one OCC value per dose)."""
    if not c.get("omega_iov"):
        return []
    return [{"id": "IOV", "effects": ["KAPPA_CL"], "covariance": diag(c["omega_iov"]),
             "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"}, "before_first_boundary": "reject"}}}]


def build_cases():
    cases = []
    # ---- Tier 2 -----------------------------------------------------------------------------
    cl_v = [("TVCL", 4.0, "L/h"), ("TVV", 40.0, "L")]
    cases.append(dict(
        name="one_cpt_iv_bolus", tier=2, fixture="one_cpt_iv", data="one_cpt_iv", admin="iv", infusion=False,
        thetas=[("TVCL", 4.0, "L/h"), ("TVV", 40.0, "L")], pert=[5.0, 33.0], etas=["ETA_CL", "ETA_V"],
        omega=[0.09, 0.04], pert_omega=[0.12, 0.06], sigma=0.02, pert_sigma=0.05,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV", "ETA_V", "L")],
        comp={"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V1_i"},
        pred="central_concentration", caps=["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        note="bolus (RATE=0)"))
    cases.append(dict(
        name="one_cpt_infusion", tier=2, fixture="one_cpt_infusion", data="one_cpt_infusion", admin="iv", infusion=True,
        thetas=[("TVCL", 5.0, "L/h"), ("TVV", 50.0, "L")], pert=[6.0, 42.0], etas=["ETA_CL", "ETA_V"],
        omega=[0.09, 0.04], pert_omega=[0.12, 0.06], sigma=0.04, pert_sigma=0.07,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV", "ETA_V", "L")],
        comp={"kind": "one_compartment_linear", "id": "PK", "administration": "infusion", "clearance": "CL_i", "volume": "V1_i"},
        pred="central_concentration", caps=["pk.one_compartment", "route.infusion", "iiv.lognormal"],
        note="constant-rate infusion (RATE>0, duration = AMT/RATE)"))
    two = [("TVCL", 4.0, "L/h"), ("TVV1", 12.0, "L"), ("TVQ", 2.0, "L/h"), ("TVV2", 25.0, "L")]
    cases.append(dict(
        name="two_cpt_iv", tier=2, fixture="two_cpt_iv", data="two_cpt_iv", admin="iv", infusion=False,
        thetas=two, pert=[5.0, 10.0, 2.6, 30.0], etas=["ETA_CL", "ETA_V1", "ETA_Q", "ETA_V2"],
        omega=[0.15] * 4, pert_omega=[0.2, 0.1, 0.12, 0.18], sigma=0.02, pert_sigma=0.05,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV1", "ETA_V1", "L"),
               lognormal("Q", "TVQ", "ETA_Q", "L/h"), lognormal("V2", "TVV2", "ETA_V2", "L")],
        comp=mammillary([{"clearance": "Q_i", "volume": "V2_i"}], {"mode": "direct", "route": "iv_bolus"}),
        pred="central_concentration", caps=["pk.mammillary", "route.iv_bolus", "iiv.lognormal"], note="bolus"))
    three = [("TVCL", 5.0, "L/h"), ("TVV1", 10.0, "L"), ("TVQ2", 2.0, "L/h"), ("TVV2", 20.0, "L"),
             ("TVQ3", 1.5, "L/h"), ("TVV3", 30.0, "L")]
    cases.append(dict(
        name="three_cpt_iv", tier=2, ferx_fd_scale=2.0, tolerance_class="fd_noisy", fd_chart_scale=0.25, fd_chart_hessian_scale=1.0, fixture="three_cpt_iv", data="three_cpt_iv", admin="iv", infusion=False,
        thetas=three, pert=[6.0, 8.5, 2.5, 17.0, 1.2, 36.0],
        etas=["ETA_CL", "ETA_V1", "ETA_Q2", "ETA_V2", "ETA_Q3", "ETA_V3"],
        omega=[0.09, 0.04, 0.04, 0.04, 0.04, 0.04], pert_omega=[0.12, 0.06, 0.05, 0.05, 0.03, 0.06], sigma=0.04, pert_sigma=0.07,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV1", "ETA_V1", "L"),
               lognormal("Q2", "TVQ2", "ETA_Q2", "L/h"), lognormal("V2", "TVV2", "ETA_V2", "L"),
               lognormal("Q3", "TVQ3", "ETA_Q3", "L/h"), lognormal("V3", "TVV3", "ETA_V3", "L")],
        comp=mammillary([{"clearance": "Q2_i", "volume": "V2_i"}, {"clearance": "Q3_i", "volume": "V3_i"}],
                        {"mode": "direct", "route": "iv_bolus"}),
        pred="central_concentration", caps=["pk.mammillary", "route.iv_bolus", "iiv.lognormal"], note="bolus"))
    # ---- Tier 3 -----------------------------------------------------------------------------
    mm = [("TVVMAX", 3.5, "mg/L/h"), ("TVKM", 5.5, "mg/L"), ("TVV", 11.0, "L"), ("TVKA", 1.3, "1/h")]
    cases.append(dict(
        name="mm_oral_ode", tier=3, fixture="mm_oral", data="mm_oral", admin="iv", infusion=False, ode=True,
        thetas=mm, pert=[4.2, 6.5, 9.5, 1.1], etas=["ETA_VMAX", "ETA_V"], omega=[0.25, 0.20], pert_omega=[0.3, 0.15],
        sigma=0.04, pert_sigma=0.07,
        indiv=[lognormal("VMAX", "TVVMAX", "ETA_VMAX", "mg/L/h"), typical("KM", "TVKM", "mg/L"),
               lognormal("V", "TVV", "ETA_V", "L"), typical("KA", "TVKA", "1/h")],
        comp={"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"], "derivatives": [
            {"op": "negate", "arg": mul(ind("KA_i"), st("Depot"))},
            sub(div(mul(ind("KA_i"), st("Depot")), ind("V_i")),
                div(mul(ind("VMAX_i"), st("Central")), {"op": "add", "args": [ind("KM_i"), st("Central")]}))],
            "dosing": {"mode": "direct", "dose_compartment": "Depot"}},
        pred={"compartment": {"id": "Central"}}, caps=["pk.generic_ode", "route.extravascular_first_order", "iiv.lognormal"],
        note="saturable elimination; Depot amount, Central concentration (FeRx convention)"))
    mm_default = dict(cases[-1])
    mm_default.update(name="mm_oral_ode_default_solver", gated=True, mantra_solver=None,
                      note="same as mm_oral_ode but MANTRA runs its shipped default generic_ode policy (bdf, with auto = tsit45 and a bdf fallback at second order; issue #251): gated, so the default's accuracy on this system cannot regress")
    cases[-1]["mantra_solver"] = "tsit45"
    cases.append(mm_default)
    cases.append(dict(
        name="oral_with_lagtime", tier=3, fixture="oral_with_lagtime", data="one_cpt_oral_lagtime", admin="extravascular", infusion=False,
        thetas=[("TVCL", 5.0, "L/h"), ("TVV", 50.0, "L"), ("TVKA", 1.5, "1/h"), ("TVLAGTIME", 0.5, "h")],
        pert=[6.0, 44.0, 1.2, 0.4], etas=["ETA_CL", "ETA_LAGTIME"], omega=[0.09, 0.10], pert_omega=[0.12, 0.07],
        sigma=0.10, pert_sigma=0.15,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), typical("V1", "TVV", "L"), typical("KA", "TVKA", "1/h"),
               lognormal("LAG", "TVLAGTIME", "ETA_LAGTIME", "h")],
        comp=mammillary([], {"mode": "absorption", "model": {
            "model": "first_order", "amount": {"source": "event"}, "rate": {"source": "individual", "id": "KA_i"},
            "lag": {"source": "individual", "id": "LAG_i"}, "bioavailability": {"source": "literal", "value": 1.0}}}),
        pred="central_concentration", caps=["pk.absorption.first_order", "iiv.lognormal"],
        note="lag is an individual parameter with IIV; pre-lag predictions are exactly zero"))
    lag = dict(cases[-1])
    lag["thetas"] = [(n, 0.55 if n == "TVLAGTIME" else v, u) for n, v, u in lag["thetas"]]
    lag.update(name="oral_with_lagtime_additive", additive=True, fd_chart_scale=0.2, sigma=0.2, pert_sigma=0.3,
               note="lag is an individual parameter with IIV; additive error replaces proportional, and the comparison point TVLAGTIME is 0.55 rather than the upstream 0.5 (declared modifications, see ferx_modification); fd_chart_scale=0.2 keeps the chart-FD stencil of FeRx's objective (+-1.6% of lag) inside the 2.4-3% distance of the nearest subject mode to a prediction kink")
    cases.append(lag)
    cases[-2]["gated"] = False
    cov = [("TVCL", 4.0, "L/h"), ("TVV1", 40.0, "L"), ("TVQ", 8.0, "L/h"), ("TVV2", 80.0, "L"), ("TVKA", 1.0, "1/h"),
           ("THETA_WT", 0.6, "1"), ("THETA_CRCL", 0.3, "1")]
    cases.append(dict(
        name="two_cpt_oral_cov", tier=3, fixture="two_cpt_oral_cov", data="two_cpt_oral_cov", admin="extravascular", infusion=False,
        covariates=("WT", "CRCL"), thetas=cov, pert=[4.8, 34.0, 6.5, 70.0, 1.3, 0.5, 0.2],
        etas=["ETA_CL", "ETA_V1", "ETA_Q", "ETA_V2", "ETA_KA"], omega=[0.15, 0.15, 0.08, 0.08, 0.20],
        pert_omega=[0.2, 0.1, 0.06, 0.1, 0.15], sigma=0.04, pert_sigma=0.07,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h", (cov_power("WT", 70.0, "THETA_WT"), cov_power("CRCL", 100.0, "THETA_CRCL"))),
               lognormal("V1", "TVV1", "ETA_V1", "L", (cov_power("WT", 70.0, "THETA_WT"),)),
               lognormal("Q", "TVQ", "ETA_Q", "L/h"), lognormal("V2", "TVV2", "ETA_V2", "L"),
               lognormal("KA", "TVKA", "ETA_KA", "1/h")],
        comp=mammillary([{"clearance": "Q_i", "volume": "V2_i"}], {"mode": "depot", "depots": [
            {"rate_constant": "KA_i", "dosing": "bolus"}]}),
        pred="central_concentration", caps=["pk.mammillary", "route.extravascular_first_order", "iiv.lognormal", "covariates.numeric"],
        note="allometric WT and CRCL power covariates on CL; WT on V1"))
    # ---- Tier 4: event semantics --------------------------------------------------------------
    warf = dict(thetas=[("TVCL", 0.2, "L/h"), ("TVV", 10.0, "L"), ("TVKA", 1.5, "1/h")], pert=[0.26, 8.5, 1.2],
                etas=["ETA_CL", "ETA_V", "ETA_KA"], omega=[0.09, 0.04, 0.30], pert_omega=[0.12, 0.06, 0.2], sigma=0.02, pert_sigma=0.05)
    oral = dict(indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV", "ETA_V", "L"), lognormal("KA", "TVKA", "ETA_KA", "1/h")],
                comp={"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i",
                      "volume": "V1_i", "absorption_rate": "KA_i"},
                pred="central_concentration", caps=["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"])
    cases.append(dict(name="warfarin_addl", tier=4, fixture="warfarin_addl", data="warfarin_addl", admin="extravascular", infusion=False, **warf, **oral,
                      note="ADDL=6, II=24 expanded into 7 explicit doses per subject (lossless, written by the port because MANTRA's CSV binding rejects ADDL)"))
    ss_warf = dict(thetas=[("TVCL", 0.134, "L/h"), ("TVV", 8.1, "L"), ("TVKA", 1.0, "1/h")], pert=[0.16, 7.0, 0.8],
                   etas=["ETA_CL", "ETA_V", "ETA_KA"], omega=[0.07, 0.02, 0.40], pert_omega=[0.09, 0.03, 0.3], sigma=0.01, pert_sigma=0.03)
    cases.append(dict(name="warfarin_ss_prehistory", tier=4, fixture="warfarin_ss", data="warfarin_ss", admin="extravascular", infusion=False,
                      ss_pre_doses=300, ss_transformed=True, **ss_warf, **oral,
                      note="SS=1, II=24: MANTRA has no steady-state dosing, so each subject gets 300 explicit prior doses every 24 h and all times shift by 7200 h (transformed arm; truncation bound in mapping)"))
    ss_q24 = dict(name="ss_oral_q24_prehistory", tier=4, fixture="ss_oral_q24", data="ss_oral_q24", admin="extravascular", infusion=False,
                  ss_pre_doses=300, ss_transformed=True,
                  thetas=[("TVCL", 2.0, "L/h"), ("TVV", 20.0, "L"), ("TVKA", 1.5, "1/h")], pert=[2.6, 16.0, 1.2],
                  etas=["ETA_CL", "ETA_V", "ETA_KA"], omega=[0.05, 0.05, 0.1], pert_omega=[0.07, 0.04, 0.12], sigma=0.02, pert_sigma=0.05,
                  **oral, note="SS=1, II=24 via 300 explicit prior doses (as warfarin_ss_prehistory); compared at the fixture's simulation truth (CL 2, V 20, KA 1.5) and a perturbation of it, because the shipped initial values are 1.5-2x off in the other direction and MANTRA cannot evaluate there (see ss_oral_q24_prehistory_upstream_init)")
    cases.append(ss_q24)
    ss_up = dict(ss_q24)
    ss_up.update(name="ss_oral_q24_prehistory_upstream_init", gated=False,
                 thetas=[("TVCL", 5.0, "L/h"), ("TVV", 5.0, "L"), ("TVKA", 4.5, "1/h")], pert=[6.0, 4.2, 3.6],
                 note="information arm: the upstream initial values (CL 5, V 5, KA 4.5; truth 2/20/1.5). The model predicts a trough of ~1e-10 where the data show 0.59 (about 3e11 sigma): MANTRA's default conditional-mode search fails with a non-positive-definite Hessian, FeRx's BFGS reaches a mode")
    cases.append(ss_up)
    cases.append(dict(
        name="dose_rate_mixed", tier=4, fixture="dose_rate", data="dose_rate", admin="iv", infusion=True,
        thetas=[("TVCL", 5.0, "L/h"), ("TVV", 50.0, "L")], pert=[6.0, 42.0], etas=["ETA_CL", "ETA_V"], omega=[0.09, 0.04], pert_omega=[0.12, 0.06],
        sigma=0.04, pert_sigma=0.07,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV", "ETA_V", "L")],
        comp={"kind": "one_compartment_linear", "id": "PK", "administration": "infusion", "clearance": "CL_i", "volume": "V1_i"},
        pred="central_concentration", caps=["pk.one_compartment", "route.infusion", "iiv.lognormal"],
        note="RATE=0 bolus and RATE>0 infusion mixed per dose within a subject (duration = AMT/RATE); observation rows carry RATE='.'"))
    cases.append(dict(
        name="reset_iv_washout", tier=4, fixture=None, ferx_from_test="tests/reset_convergence.rs", data="reset_iv_washout", admin="iv", infusion=False,
        thetas=[("TVCL", 2.0, "L/h"), ("TVV", 20.0, "L")], pert=[2.4, 17.0], etas=["ETA_CL", "ETA_V"], omega=[0.05, 0.05], pert_omega=[0.07, 0.04],
        sigma=0.02, pert_sigma=0.05,
        indiv=[lognormal("CL", "TVCL", "ETA_CL", "L/h"), lognormal("V1", "TVV", "ETA_V", "L")],
        comp={"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V1_i"},
        pred="central_concentration", caps=["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        note="EVID=4 (reset then dose) -> a `reset` record at the same time, ordered before the dose; compartments return to zero at 12 h"))
    # ---- Tier 6: censoring -----------------------------------------------------------------------
    bloq = dict(tier=6, tolerance_class="censored", fixture="warfarin_bloq", data="warfarin_bloq", admin="extravascular", infusion=False, censored=True, **warf, **oral)
    cases.append(dict(name="warfarin_bloq", note="M3 left censoring, CENS=1 rows (LLOQ 2.0, 9% of observations) -> censored_observation records", **bloq))
    for frac in (0.25, 0.40):
        cases.append(dict(name=f"warfarin_bloq_f{int(frac * 100)}", recensor_fraction=frac,
                          note=f"upstream data re-censored deterministically so {int(frac * 100)}% of observations fall below a raised LLOQ (derived file shared by both tools)", **bloq))
    # ---- Tier 5: hierarchy / IOV -------------------------------------------------------------
    iov_indiv = [{"id": "CL_i", "unit": U("L/h"), "expression": mul(fx("TVCL"), {"op": "exp", "arg": {"op": "add", "args": [
        {"op": "random_effect", "id": "ETA_CL"}, {"op": "random_effect", "id": "KAPPA_CL"}]}})},
        lognormal("V1", "TVV", "ETA_V", "L"), lognormal("KA", "TVKA", "ETA_KA", "1/h")]
    iov = dict(tier=5, admin="extravascular", infusion=False, omega_iov=[0.01], pert_omega_iov=[0.02], population_derivative_points=["init_mode"], **{**warf, "sigma": 0.2, "pert_sigma": 0.12},
               **{**oral, "indiv": iov_indiv})
    cases.append(dict(name="warfarin_iov", fixture="warfarin_iov", data="warfarin_iov",
                      note="IOV on CL: kappa ~ N(0, 0.01) per occasion; the OCC column (one value per dose) becomes a dose-triggered occasion block with independent draws; two occasions per subject", **iov))
    cases.append(dict(name="warfarin_iov_uneven", fixture="warfarin_iov", data="warfarin_iov", drop_second_occasion_odd_ids=True,
                      note="derived dataset: the second occasion (OCC=2 rows) of odd-numbered subjects is removed, so subjects have one or two occasions (latent widths 4 and 5); both tools read the same derived file", **iov))
    cases.append(dict(name="warfarin_iov_bloq", fixture="warfarin_iov_bloq", data="warfarin_iov_bloq", censored=True, tolerance_class="censored",
                      note="IOV with M3 left censoring (CENS=1 -> censored_observation)", **{**iov, "sigma": 0.1, "pert_sigma": 0.07}))
    # ---- Tier 6: two endpoints with independent residual models ------------------------------------
    def pkpd_package(c):
        iv = lambda i: {"op": "individual", "id": i}  # noqa: E731
        st = lambda i: {"op": "state", "id": i}  # noqa: E731
        return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
            "id": "ferx-pkpd-nonmem",
            "parameters": [{"id": "TVCL", "value": 2.0, "unit": U("L/h"), "domain": "positive", "role": "structural"},
                           {"id": "TVV", "value": 20.0, "unit": U("1"), "domain": "positive", "role": "structural"},
                           {"id": "TVKE0", "value": 0.5, "unit": U("1/h"), "domain": "positive", "role": "structural"},
                           {"id": "PROP_ERR_PK", "value": 0.10, "unit": U("1"), "domain": "nonnegative", "role": "residual"},
                           {"id": "ADD_ERR_PD", "value": 0.50, "unit": U("1"), "domain": "nonnegative", "role": "residual"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [lognormal("CL", "TVCL", "ETA_CL", "L/h"), typical("V", "TVV", "1"), typical("KE0", "TVKE0", "1/h"),
                                      {"id": "INVV_i", "unit": U("1"), "expression": div({"op": "constant", "value": 1.0}, fx("TVV"))}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central", "Effect"], "derivatives": [
                {"op": "negate", "arg": mul(div(iv("CL_i"), iv("V_i")), st("Central"))},
                mul(iv("KE0_i"), sub(st("Central"), st("Effect")))],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "dose_values": {"bioavailability": {"source": "individual", "id": "INVV_i"}},
            "endpoints": [{"id": "DV_PK", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_ERR_PK"}},
                          {"id": "DV_PD", "component": "PK", "prediction": {"compartment": {"id": "Effect"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "ADD_ERR_PD"}}]},
            "data_bindings": [], "capability_requirements": ["pk.generic_ode", "iiv.lognormal"], "extensions": {}}
    cases.append(dict(
        name="pkpd_two_endpoint", tier=6, fixture="pkpd_nonmem", data="pkpd_nonmem", admin="iv", infusion=False, ode=True, package_fn=pkpd_package,
        endpoints_by_cmt={"1": "DV_PK", "2": "DV_PD"},
        thetas=[("TVCL", 2.0, "L/h"), ("TVV", 20.0, "L"), ("TVKE0", 0.5, "1/h")], pert=[2.4, 17.0, 0.7],
        etas=["ETA_CL"], omega=[0.09], pert_omega=[0.12], sigma=None, pert_sigma=None,
        sigmas=[("PROP_ERR_PK", 0.10, 0.15), ("ADD_ERR_PD", 0.50, 0.7)],
        indiv=[], comp={}, pred="", caps=[],
        note="two endpoints from one ODE (plasma amount/V with proportional error; effect compartment with additive error), CMT 1/2 -> endpoint DV_PK/DV_PD; the bolus is scaled by dose_values.bioavailability = 1/V so the central state is a concentration (MANTRA's endpoint prediction is a raw state with no implicit division by V, and its unit check requires a dimensionless bioavailability, so the volume TVV/V_i is declared dimensionless (a knowing unit annotation, recorded under constructs.transformed))"))
    return cases


REJECTED = [
    {"upstream": "examples/zero_order_absorption.ferx", "tier": 3, "reason": "ships no dataset: the fixture has a [simulation] block and FeRx draws its own data, so there is no shared record set to compare on. A port would need a MANTRA-simulated dataset, which tests nothing about FeRx's likelihood. Not ported."},
    {"upstream": "examples/fluconazole_free_total_analytic.ferx", "tier": 6, "reason": "FeRx's [scaling] readout `y = if (FREE == 0) central/V + BMAX*C/(KD+C) else central/V` switches the observed quantity per record on a data covariate over an analytical kernel. MANTRA's endpoint prediction is either the kernel's central concentration or a raw ODE compartment state, and an analytical kernel has no per-record readout; expressing it would mean moving the PK to a generic_ode with a bound-drug state, which changes the model rather than porting it. Not ported."},
    {"upstream": "MANTRA group-level and period-level random-effect blocks (#81)", "tier": 5, "reason": "FeRx has a subject level and one occasion (kappa) level only; there is nothing to compare these against. Tier 5 therefore covers balanced and uneven-occasion IOV and IOV with censoring; correlated kappas and kappas on several parameters were not exercised."},
    {"upstream": "examples/one_cpt_transit.ferx", "tier": 3, "reason": "[simulation]-only fixture with no committed dataset; same reason as zero_order_absorption. data/transit_oral.csv exists but belongs to a different fixture with a different transit parameterization (MTT/N versus KTR), so it is not paired here."},
]


def points(c):
    th = [t[1] for t in c["thetas"]]
    names = [t[0] for t in c["thetas"]]
    out = []
    for pid, vals, om, sg, eta, iov in [("init_eta0", th, c["omega"], c["sigma"], "zero", (c.get("omega_iov") or [0])[0]),
                                        ("init_mode", th, c["omega"], c["sigma"], "mode", (c.get("omega_iov") or [0])[0]),
                                        ("perturbed_eta0", c["pert"], c["pert_omega"], c["pert_sigma"], "zero", (c.get("pert_omega_iov") or [0])[0]),
                                        ("perturbed_mode", c["pert"], c["pert_omega"], c["pert_sigma"], "mode", (c.get("pert_omega_iov") or [0])[0])]:
        out.append({"id": pid, "eta": eta,
                    "mantra": {"parameters": {**dict(zip(names, vals)), **({n: (i0 if pid.startswith("init") else p0) for n, i0, p0 in c["sigmas"]} if c.get("sigmas") else {("ADD_ERR" if c.get("additive") else "PROP_ERR"): sg})}, "covariance": diag(om),
                               **({"covariance_iov": diag([iov])} if c.get("omega_iov") else {})},
                    "ferx": {"theta": vals, "omega": diag(om), "sigma": [(i0 if pid.startswith("init") else p0) for _, i0, p0 in c["sigmas"]] if c.get("sigmas") else [sg], "eta": eta, "agq_nodes": [3, 5, 9],
                             **({"omega_iov": diag([iov])} if c.get("omega_iov") else {})}})
    return out


for c in build_cases():
    case = root / "validation/ferx/cases" / c["name"]
    (case / "mantra").mkdir(parents=True, exist_ok=True)
    (case / "ferx").mkdir(parents=True, exist_ok=True)
    data_src = ck / f"data/{c['data']}.csv"
    upstream_data = data_src
    if c.get("drop_second_occasion_odd_ids"):
        rows = [r for r in csv.DictReader(open(data_src)) if not (int(r["ID"]) % 2 == 1 and r["OCC"] == "2")]
        data_src = case / "ferx/derived_data.csv"
        (case / "ferx").mkdir(parents=True, exist_ok=True)
        with open(data_src, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    if c.get("recensor_fraction"):
        # Deterministic re-censoring: every quantified observation below the LLOQ chosen to censor `fraction` of all
        # observations becomes CENS=1 with DV = LLOQ. Both tools read the same derived file.
        rows = list(csv.DictReader(open(data_src)))
        obs = sorted(float(r["DV"]) for r in rows if r["EVID"] == "0" and r["MDV"] == "0")
        lloq = obs[int(c["recensor_fraction"] * len(obs))]
        for r in rows:
            if r["EVID"] == "0" and r["MDV"] == "0" and float(r["DV"]) < lloq:
                r["DV"], r["CENS"] = repr(lloq), "1"
        data_src = case / "ferx/derived_data.csv"
        (case / "ferx").mkdir(parents=True, exist_ok=True)
        with open(data_src, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        c["_lloq"] = lloq
    if c.get("ferx_from_test"):
        import re
        src = ck / c["ferx_from_test"]
        text = re.search(r'RESET_IV_MODEL: &str = r#"(.*?)"#;', src.read_text(), re.S).group(1).lstrip("\n")
    else:
        src = ck / f"examples/{c['fixture']}.ferx"
        text = src.read_text()
    ode = c.get("ode", False)
    if ode:
        assert "[fit_options]" in text
        text = text.rstrip("\n") + "\n  ode_reltol  = 1e-11\n  ode_abstol  = 1e-13\n"
    if c.get("additive"):
        assert "sigma PROP_ERR ~ 0.10 (sd)" in text and "DV ~ proportional(PROP_ERR)" in text
        text = text.replace("sigma PROP_ERR ~ 0.10 (sd)", "sigma ADD_ERR ~ 0.2 (sd)").replace("DV ~ proportional(PROP_ERR)", "DV ~ additive(ADD_ERR)")
    (case / "ferx/model.ferx").write_bytes(text.encode())
    if data_src != case / "ferx/data.csv":
        shutil.copy(data_src, case / "ferx/data.csv")
    if c.get("recensor_fraction") or c.get("drop_second_occasion_odd_ids"):
        data_src.unlink()
        data_src = case / "ferx/data.csv"
    (case / "mantra/model.template.json").write_bytes((json.dumps(
        c["package_fn"](c) if c.get("package_fn") else package(c["name"], c["thetas"], c["etas"], diag(c["omega"]), c["sigma"], c["indiv"], c["comp"], c["pred"], c["caps"], c.get("additive", False), extra_random_effects=iov_blocks(c)), indent=2) + "\n").encode())
    (case / "mantra/events.json").write_bytes((json.dumps(
        events(data_src, c["admin"], c.get("covariates", ()), infusion=c["infusion"], ss_pre_doses=c.get("ss_pre_doses", 0), endpoints_by_cmt=c.get("endpoints_by_cmt")), indent=2) + "\n").encode())
    (case / "points.json").write_bytes((json.dumps(points(c), indent=2) + "\n").encode())
    params = [{"name": n, "natural_scale": "log" if "THETA_" not in n else "identity", "unit": u, "mantra": n, "ferx": {"theta": i}}
              for i, (n, _, u) in enumerate(c["thetas"])]
    if c.get("sigmas"):
        params += [{"name": n, "form": "sd", "mantra": n, "ferx": {"sigma": i}} for i, (n, _, _) in enumerate(c["sigmas"])]
    else:
        rname = "ADD_ERR" if c.get("additive") else "PROP_ERR"
        params.append({"name": rname, "form": "sd", "mantra": rname, "ferx": {"sigma": 0}})
    mapping = {
        "case": c["name"], "tier": c["tier"], "gated": c.get("gated", True), "mantra_ode_solver": c.get("mantra_solver"), "fd_chart_scale": c.get("fd_chart_scale", 0.5), "fd_chart_hessian_scale": c.get("fd_chart_hessian_scale", c.get("fd_chart_scale", 0.5)), "ferx_fd_scale": c.get("ferx_fd_scale"), **({"population_derivative_points": c["population_derivative_points"]} if c.get("population_derivative_points") else {}), "tolerance_class": c.get("tolerance_class", "ode_nonlinear" if ode else "default"),
        "mantra_modification": (f"generic_ode stepper {c['mantra_solver']} at every derivative order (MANTRA_ODE_SOLVER); bdf at every order is 100-200x less accurate on this system (the shipped default now uses tsit45 at second order and is gated in mm_oral_ode_default_solver), see reports/mm_ode_oracle.json" if c.get("mantra_solver") else "none (shipped default RuntimePolicy: bdf, auto at second order)"),
        "ferx_modification": ("ode_reltol=1e-11, ode_abstol=1e-13 appended to [fit_options]; verbatim file hash is under upstream.files" if ode
                              else "residual model changed from proportional(PROP_ERR) to additive(ADD_ERR) because pre-lag predictions are exactly 0 and a proportional sd is then 0 (MANTRA refuses, FeRx floors the variance at 1e-12: see oral_with_lagtime); the comparison point uses TVLAGTIME=0.55 because at the upstream 0.5 and eta=0 the individual lag equals the observation time 0.5, where the prediction (t-lag)+ has a kink and no second derivative; verbatim file hash is under upstream.files" if c.get("additive")
                              else "none (verbatim upstream file)"),
        "upstream": {"repo": "FeRx-NLME/ferx-core", "commit": PIN, "license": "MIT (ferx-core LICENSE)",
                     "files": {(c["ferx_from_test"] if c.get("ferx_from_test") else f"examples/{c['fixture']}.ferx"): sha(src), f"data/{c['data']}.csv": sha(upstream_data)}},
        "mantra_artifacts": {"model_template": "mantra/model.template.json", "events": "mantra/events.json"},
        "ferx_artifacts": {"model": "ferx/model.ferx", "data": "ferx/data.csv"},
        "parameters": params,
        "omega": {"form": "variance/covariance", "random_effect_order": c["etas"], "structure": "diagonal",
                  "ferx_omega_order": c["etas"]},
        "residual_error": ("additive: sd = ADD_ERR (FeRx additive(SD) / MANTRA additive_normal)" if c.get("additive")
                           else "proportional: sd = PROP_ERR * pred (FeRx proportional(SD) / MANTRA proportional_normal)"),
        "record_mapping": {"observation": "EVID=0, MDV=0, numeric DV -> observation",
                           "dose": f"EVID=1 AMT -> {c['admin']} dose event; {c['note']}",
                           "missing": "MDV=1 observation rows -> missing_observation records (kept in the document; FeRx skips MDV=1 rows)",
                           "censored": ("CENS=1 rows (DV = LLOQ) -> censored_observation records with lloq; FeRx M3 -log Phi((LLOQ-f)/sd), MANTRA left-censored contribution; the 2*pi offset counts quantified rows only" if c.get("censored") else "none"), "excluded": "none", "aggregate": "none"},
        "event_semantics": c["note"], "covariates": list(c.get("covariates", ())) or "none",
        "objective": {"objective_id": "laplace_exact_hessian_n1", "normalization": {
            "mantra": "full negative log joint density, all 2*pi constants included",
            "ferx": "drops (n_obs+q)/2*log(2*pi) per subject in Q and n_obs/2*log(2*pi) in the Laplace total"}},
        "constructs": ({"exact": ["structure", "omega", "sigma", "objective"], "transformed": ["events: SS=1 steady state written as a finite explicit pre-dose history"],
                       "unsupported": [], "rejected": ["exact steady-state dosing (SS): MANTRA's CSV binding and event model have no SS semantic"]}
                      if c.get("ss_transformed") else
                      {"exact": ["omega", "sigma", "events", "objective"], "transformed": ["structure: amount/V endpoint expressed as a concentration state with dose_values.bioavailability = 1/V, with the volume parameter declared dimensionless because MANTRA's unit check requires a dimensionless bioavailability"], "unsupported": [], "rejected": []}
                      if c.get("package_fn") else
                      {"exact": ["structure", "omega", "sigma", "events", "objective"], "transformed": [], "unsupported": [], "rejected": []}),
    }
    (case / "mapping.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
    print("wrote", case)
(root / "validation/ferx/rejected_ports.json").write_bytes((json.dumps(
    {"commit": PIN, "rejected": REJECTED}, indent=2) + "\n").encode())
