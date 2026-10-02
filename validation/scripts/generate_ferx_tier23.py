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


def package(case, thetas, etas, omega, sigma, indiv, comp, pred, caps, additive=False):
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
        "id": f"ferx-{case}",
        "parameters": [{"id": n, "value": v, "unit": U(u), "domain": "positive", "role": "structural"} for n, v, u in thetas]
        + [{"id": "ADD_ERR" if additive else "PROP_ERR", "value": sigma, "unit": U("mg/L" if additive else "1"),
            "domain": "nonnegative", "role": "residual"}],
        "random_effects": [{"id": "IIV", "effects": etas, "covariance": omega}],
        "individual_parameters": indiv, "components": [comp], "endpoints": endpoint(pred, additive)},
        "data_bindings": [], "capability_requirements": caps, "extensions": {}}


def mammillary(peripherals, dosing):
    return {"kind": "mammillary_linear", "id": "PK", "central_clearance": "CL_i", "central_volume": "V1_i",
            "peripherals": peripherals, "dosing": dosing}


def diag(vals):
    return [[v if i == j else 0.0 for j in range(len(vals))] for i, v in enumerate(vals)]


def events(csv_path, admin, covariates=(), cmt_is_dose=False, infusion=False):
    recs, row = [], 0
    seen_cov = {}
    for r in csv.DictReader(open(csv_path)):
        sid, t = r["ID"], float(r["TIME"])
        for c in covariates:
            if sid not in seen_cov.setdefault(c, set()):
                seen_cov[c].add(sid)
                recs.append({"subject": sid, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                             "value": float(r[c]), "covariate": c})
        if r["EVID"] == "1":
            d = {"subject": sid, "time": t, "order": 0, "source_row": row, "kind": "dose",
                 "administration": admin, "amount": float(r["AMT"])}
            if infusion and float(r["RATE"]) > 0:
                d.update(rate=float(r["RATE"]), duration=float(r["AMT"]) / float(r["RATE"]))
            else:
                assert float(r["RATE"]) == 0, "RATE>0 only on infusion cases"
            recs.append(d)
        else:
            if r["MDV"] == "1" or r["DV"] == ".":
                # MDV=1 observation row: a missing record state, kept (never dropped or turned into a zero).
                recs.append({"subject": sid, "time": t, "order": None, "source_row": row, "kind": "missing_observation"})
            else:
                recs.append({"subject": sid, "time": t, "order": None, "source_row": row, "kind": "observation",
                             "value": float(r["DV"])})
        row += 1
    doc = {"schema_version": "mantra.events/v1alpha5", "records": recs}
    if covariates:
        doc["units"] = {"time": "h", "amount": "mg", "concentration": "mg/L"}
        doc["covariates"] = [{"id": c, "value": {"type": "numeric", "unit": "1"}, "missingness": {"policy": "forbidden"}}
                             for c in covariates]
    return doc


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
    mm_default.update(name="mm_oral_ode_default_solver", gated=False, mantra_solver=None,
                      note="same as mm_oral_ode but MANTRA runs its default generic_ode stepper (bdf): an ungated accuracy arm")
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
    return cases


REJECTED = [
    {"upstream": "examples/zero_order_absorption.ferx", "tier": 3, "reason": "ships no dataset: the fixture has a [simulation] block and FeRx draws its own data, so there is no shared record set to compare on. A port would need a MANTRA-simulated dataset, which tests nothing about FeRx's likelihood. Not ported."},
    {"upstream": "examples/one_cpt_transit.ferx", "tier": 3, "reason": "[simulation]-only fixture with no committed dataset; same reason as zero_order_absorption. data/transit_oral.csv exists but belongs to a different fixture with a different transit parameterization (MTT/N versus KTR), so it is not paired here."},
]


def points(c):
    th = [t[1] for t in c["thetas"]]
    names = [t[0] for t in c["thetas"]]
    out = []
    for pid, vals, om, sg, eta in [("init_eta0", th, c["omega"], c["sigma"], "zero"), ("init_mode", th, c["omega"], c["sigma"], "mode"),
                                   ("perturbed_eta0", c["pert"], c["pert_omega"], c["pert_sigma"], "zero"),
                                   ("perturbed_mode", c["pert"], c["pert_omega"], c["pert_sigma"], "mode")]:
        out.append({"id": pid, "eta": eta,
                    "mantra": {"parameters": {**dict(zip(names, vals)), ("ADD_ERR" if c.get("additive") else "PROP_ERR"): sg}, "covariance": diag(om)},
                    "ferx": {"theta": vals, "omega": diag(om), "sigma": [sg], "eta": eta, "agq_nodes": [3, 5, 9]}})
    return out


for c in build_cases():
    case = root / "validation/ferx/cases" / c["name"]
    (case / "mantra").mkdir(parents=True, exist_ok=True)
    (case / "ferx").mkdir(parents=True, exist_ok=True)
    src, data_src = ck / f"examples/{c['fixture']}.ferx", ck / f"data/{c['data']}.csv"
    text = src.read_text()
    ode = c.get("ode", False)
    if ode:
        assert "[fit_options]" in text
        text = text.rstrip("\n") + "\n  ode_reltol  = 1e-11\n  ode_abstol  = 1e-13\n"
    if c.get("additive"):
        assert "sigma PROP_ERR ~ 0.10 (sd)" in text and "DV ~ proportional(PROP_ERR)" in text
        text = text.replace("sigma PROP_ERR ~ 0.10 (sd)", "sigma ADD_ERR ~ 0.2 (sd)").replace("DV ~ proportional(PROP_ERR)", "DV ~ additive(ADD_ERR)")
    (case / "ferx/model.ferx").write_text(text)
    shutil.copy(data_src, case / "ferx/data.csv")
    (case / "mantra/model.template.json").write_text(json.dumps(
        package(c["name"], c["thetas"], c["etas"], diag(c["omega"]), c["sigma"], c["indiv"], c["comp"], c["pred"], c["caps"], c.get("additive", False)), indent=2) + "\n")
    (case / "mantra/events.json").write_text(json.dumps(
        events(data_src, c["admin"], c.get("covariates", ()), infusion=c["infusion"]), indent=2) + "\n")
    (case / "points.json").write_text(json.dumps(points(c), indent=2) + "\n")
    params = [{"name": n, "natural_scale": "log" if "THETA_" not in n else "identity", "unit": u, "mantra": n, "ferx": {"theta": i}}
              for i, (n, _, u) in enumerate(c["thetas"])]
    rname = "ADD_ERR" if c.get("additive") else "PROP_ERR"
    params.append({"name": rname, "form": "sd", "mantra": rname, "ferx": {"sigma": 0}})
    mapping = {
        "case": c["name"], "tier": c["tier"], "gated": c.get("gated", True), "mantra_ode_solver": c.get("mantra_solver"), "fd_chart_scale": c.get("fd_chart_scale", 0.5), "fd_chart_hessian_scale": c.get("fd_chart_hessian_scale", c.get("fd_chart_scale", 0.5)), "ferx_fd_scale": c.get("ferx_fd_scale"), "tolerance_class": c.get("tolerance_class", "ode_nonlinear" if ode else "default"),
        "mantra_modification": (f"generic_ode stepper {c['mantra_solver']} at every derivative order (MANTRA_ODE_SOLVER); the default bdf is 100-200x less accurate on this system, see reports/mm_ode_oracle.json" if c.get("mantra_solver") else "none (default RuntimePolicy)"),
        "ferx_modification": ("ode_reltol=1e-11, ode_abstol=1e-13 appended to [fit_options]; verbatim file hash is under upstream.files" if ode
                              else "residual model changed from proportional(PROP_ERR) to additive(ADD_ERR) because pre-lag predictions are exactly 0 and a proportional sd is then 0 (MANTRA refuses, FeRx floors the variance at 1e-12: see oral_with_lagtime); the comparison point uses TVLAGTIME=0.55 because at the upstream 0.5 and eta=0 the individual lag equals the observation time 0.5, where the prediction (t-lag)+ has a kink and no second derivative; verbatim file hash is under upstream.files" if c.get("additive")
                              else "none (verbatim upstream file)"),
        "upstream": {"repo": "FeRx-NLME/ferx-core", "commit": PIN, "license": "MIT (ferx-core LICENSE)",
                     "files": {f"examples/{c['fixture']}.ferx": sha(src), f"data/{c['data']}.csv": sha(data_src)}},
        "mantra_artifacts": {"model_template": "mantra/model.template.json", "events": "mantra/events.json"},
        "ferx_artifacts": {"model": "ferx/model.ferx", "data": "ferx/data.csv"},
        "parameters": params,
        "omega": {"form": "variance/covariance", "random_effect_order": c["etas"], "structure": "diagonal",
                  "ferx_omega_order": c["etas"]},
        "residual_error": ("additive: sd = ADD_ERR (FeRx additive(SD) / MANTRA additive_normal)" if c.get("additive")
                           else "proportional: sd = PROP_ERR * pred (FeRx proportional(SD) / MANTRA proportional_normal)"),
        "record_mapping": {"observation": "EVID=0, MDV=0, numeric DV -> observation",
                           "dose": f"EVID=1 AMT -> {c['admin']} dose event; {c['note']}",
                           "missing": "MDV=1 observation rows -> missing_observation records (kept in the document; FeRx skips MDV=1 rows)", "censored": "none", "excluded": "none", "aggregate": "none"},
        "event_semantics": c["note"], "covariates": list(c.get("covariates", ())) or "none",
        "objective": {"objective_id": "laplace_exact_hessian_n1", "normalization": {
            "mantra": "full negative log joint density, all 2*pi constants included",
            "ferx": "drops (n_obs+q)/2*log(2*pi) per subject in Q and n_obs/2*log(2*pi) in the Laplace total"}},
        "constructs": {"exact": ["structure", "omega", "sigma", "events", "objective"], "transformed": [], "unsupported": [], "rejected": []},
    }
    (case / "mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    print("wrote", case)
(root / "validation/ferx/rejected_ports.json").write_text(json.dumps(
    {"commit": PIN, "rejected": REJECTED}, indent=2) + "\n")
