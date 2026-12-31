#!/usr/bin/env python3
"""Issue #306, stage C8: the headline mechanistic fixtures of the global-start campaign and their
identifiability gate.

    uv run python3 validation/global_start/generate_fixtures.py fixtures   # models, designs, data, manifest
    uv run python3 validation/global_start/generate_fixtures.py gate       # the three checks and the summary
    uv run python3 validation/global_start/generate_fixtures.py all        # both, in that order

`fixtures` writes, deterministically, every model package and event document under
`validation/global_start/fixtures/`, simulating the observations with MANTRA's own seeded simulator
(`mantra simulate --seed`), and `fixtures/fixtures.json`, the manifest of truths, seeds and designs.
`gate` runs, per fixture, `mantra identifiability` (operator at the truth, a Sobol' point audit inside
the comparison's search box, the ambiguity probe), a `mantra fit` from the truth with its uncertainty
report, and writes `reports/identifiability_<fixture>.json`, `reports/recovery_<fixture>.json` and
`reports/identifiability_gate.json` (pass/fail of each check, with the reason, and the SHA-256 of the
fixture's model and events). The structural result of each fixture is cited, not computed, in
`IDENTIFIABILITY.md`; the Taylor-series rank written to `reports/identifiability_structural.json` is an
external (SymPy) computation recorded beside the citations, never a MANTRA claim.

The binary is `target/release/mantra` (`cargo build --release -p mantra-cli`), or `$MANTRA_BIN`.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation" / "scripts"))
from evidence_provenance import provenance  # noqa: E402
HERE = ROOT / "validation" / "global_start"
FIXTURES = HERE / "fixtures"
REPORTS = HERE / "reports"
MANTRA = Path(os.environ.get("MANTRA_BIN", ROOT / "target" / "release" / "mantra"))
LN10 = math.log(10.0)
# The comparison's search box: +/- log(10) in every log-chart coordinate around the truth.
SEARCH_BOX_CHART_RADIUS = LN10


# ------------------------------------------------------------------------------------------- file writing
def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fx(i):
    return {"op": "fixed", "id": i}


def ind(i):
    return {"op": "individual", "id": i}


def st(i):
    return {"op": "state", "id": i}


def const(v):
    return {"op": "constant", "value": v}


def mul(*a):
    return {"op": "multiply", "args": list(a)}


def add(*a):
    return {"op": "add", "args": list(a)}


def neg(a):
    return {"op": "negate", "arg": a}


def div(n, d):
    return {"op": "divide", "numerator": n, "denominator": d}


def log(a):
    return {"op": "log", "arg": a}


def exp_eta(i):
    return {"op": "exp", "arg": {"op": "random_effect", "id": i}}


def parameter(pid, value, unit, role="structural", domain="positive"):
    return {"id": pid, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def individual(pid, unit, expression):
    return {"id": pid, "unit": {"symbol": unit}, "expression": expression}


def package(model_id, parameters, random_effects, individuals, component, endpoints, interface=None):
    model = {
        "id": model_id,
        "parameters": parameters,
        "random_effects": random_effects,
        "individual_parameters": individuals,
        "components": [component],
        "endpoints": endpoints,
    }
    if interface is not None:
        model["interface"] = interface
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode"],
        "extensions": {},
    }


# ------------------------------------------------------------------------------------------------- full TMDD
# Mager & Jusko (2001), amounts in nmol with V = 1 (so an amount is a concentration in nM), time in h.
# The truths are the stepper-default ladder's (`validation/scripts/generic_ode_stepper_grid.py`,
# `tmdd_model`) at its kon = 1 rung; the residual parameters and the second endpoint are this fixture's.
TMDD_TRUTH = {"KEL": 0.1, "KON": 1.0, "KOFF": 0.2, "KSYN": 2.0, "KDEG": 0.2, "KINT": 0.1}
TMDD_RESIDUAL = {"PROP_C": 0.1, "PROP_RTOT": 0.1}
TMDD_OMEGA = [[0.09, 0.0], [0.0, 0.09]]
TMDD_DOSES = [3.0, 30.0, 300.0]  # nmol: below R0 = 10, a few times R0, saturating by 30x
TMDD_TIMES = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 48.0, 72.0, 96.0, 120.0, 168.0]


def tmdd_model():
    parameters = [parameter(k, v, "1/h") for k, v in TMDD_TRUTH.items()]
    parameters[1]["unit"] = {"symbol": "1/(nmol.h)"}  # KON: per amount (V = 1) per time
    parameters[3]["unit"] = {"symbol": "nmol/h"}  # KSYN: a synthesis rate
    parameters += [parameter(k, v, "1", role="residual", domain="nonnegative") for k, v in TMDD_RESIDUAL.items()]
    individuals = [
        individual("KEL_i", "1/h", mul(fx("KEL"), exp_eta("ETA_KEL"))),
        individual("KSYN_i", "nmol/h", mul(fx("KSYN"), exp_eta("ETA_KSYN"))),
        individual("R0_i", "nmol", div(mul(fx("KSYN"), exp_eta("ETA_KSYN")), fx("KDEG"))),
        individual("KON_i", "1/(nmol.h)", fx("KON")),
        individual("KOFF_i", "1/h", fx("KOFF")),
        individual("KDEG_i", "1/h", fx("KDEG")),
        individual("KINT_i", "1/h", fx("KINT")),
    ]
    c, r, rc = st("C"), st("R"), st("RC")
    binding = mul(ind("KON_i"), c, r)
    component = {
        "kind": "generic_ode",
        "id": "TMDD",
        "compartments": ["C", "R", "RC"],
        "derivatives": [
            add(neg(mul(ind("KEL_i"), c)), neg(binding), mul(ind("KOFF_i"), rc)),
            add(ind("KSYN_i"), neg(mul(ind("KDEG_i"), r)), neg(binding), mul(ind("KOFF_i"), rc)),
            add(binding, neg(mul(add(ind("KOFF_i"), ind("KINT_i")), rc))),
        ],
        "dosing": {"mode": "routes", "iv": {"compartment": "C"}},
        "initial_state": {"R": {"source": "individual", "id": "R0_i"}},
    }
    interface = {"inputs": [], "outputs": [{"id": "RTOT", "expression": add(r, rc)}]}
    endpoints = [
        {"id": "FREE_DRUG", "component": "TMDD", "prediction": {"compartment": {"id": "C"}},
         "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_C"}},
        {"id": "TOTAL_TARGET", "component": "TMDD", "prediction": {"output": {"id": "RTOT"}},
         "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_RTOT"}},
    ]
    random_effects = [{"id": "IIV", "effects": ["ETA_KEL", "ETA_KSYN"], "covariance": TMDD_OMEGA}]
    return package("global_start_full_tmdd", parameters, random_effects, individuals, component, endpoints,
                   interface)


# Free drug is sampled while the typical subject's free drug stays above about 1e-3 nM (an assay's reach; the
# terminal phase below it is the complex's internalization, which total target already carries); total
# target at every time, through the recovery to baseline.
TMDD_FREE_DRUG_LAST = {3.0: 36.0, 30.0: 48.0, 300.0: 96.0}


def tmdd_design():
    arms = []
    for dose in TMDD_DOSES:
        observations = []
        for t in TMDD_TIMES:
            if t <= TMDD_FREE_DRUG_LAST[dose]:
                observations.append((t, "FREE_DRUG"))
            observations.append((t, "TOTAL_TARGET"))
        arms.append({"arm": f"iv_{dose:g}_nmol", "subjects": 10,
                     "doses": [{"time": 0.0, "administration": "iv", "amount": dose}],
                     "observations": observations})
    return arms


# ------------------------------------------------------------------------------- target-cell-limited viral
# Baccam et al. (2006) target-cell-limited model with T0 fixed and the cell states written relative to it,
# tau = T / T0 and iota = I_SCALE I / T0 (infected cells per million target cells at baseline), and the viral load
# carried as its logarithm relative to a fixed reference, W = ln(V / V_REF):
#   d tau/dt = -beta tau V,  d iota/dt = I_SCALE beta tau V - delta iota,
#   dW/dt = PT0 iota exp(-W) / (I_SCALE V_REF) - c,  V = V_REF exp(W),
# which is dT/dt = -beta T V, dI/dt = beta T V - delta I, dV/dt = p I - c V with PT0 = p T0. Two scalings keep
# every state where a solver's absolute tolerance (1e-10 by default) is negligible: an infected fraction starts
# near 1e-7, so it is counted per million; and a viral load that decays by tens of decades is never a state that
# rounding can drive through zero, so it is carried as a logarithm (the observation is
# log10 V = (W + ln V_REF) / ln 10). V_REF = 1e-6 TCID50/mL and I_SCALE = 1e6 are constants of the formulation,
# not parameters: V_REF keeps W(0) = ln(V0 / V_REF) non-negative over the whole search box, as the grammar requires
# of an initial state.
# Time in days, V in TCID50/mL. iota(0) = 0, tau(0) = 1, V(0) = V0 estimated. Design truths of the order of
# Baccam's influenza estimates.
TCL_T0 = 4.0e8  # cells/mL, fixed (recorded; it enters only through PT0 = p T0)
TCL_TRUTH = {"BETA": 2.7e-5, "DELTA": 4.0, "PT0": 1.2e-2 * TCL_T0, "CLEAR": 3.0, "V0": 9.3e-2}
TCL_RESIDUAL = {"SIGMA_LOG10V": 0.25}
TCL_OMEGA = [[0.09, 0.0], [0.0, 0.09]]
TCL_TIMES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
TCL_LLOQ_LOG10 = 0.5  # log10 TCID50/mL
TCL_V_REF = 1.0e-6  # TCID50/mL, the reference of the log state
TCL_I_SCALE = 1.0e6  # infected cells per million baseline target cells


def tcl_model():
    # The viral load is the number V of TCID50/mL, a plain number, which its logarithm needs: V0 is "1", BETA is per
    # unit V per day and PT0 = p T0 is V per day per unit tau.
    units = {"BETA": "1/d", "DELTA": "1/d", "PT0": "1/d", "CLEAR": "1/d", "V0": "1"}
    parameters = [parameter(k, v, units[k]) for k, v in TCL_TRUTH.items()]
    parameters += [parameter(k, v, "1", role="residual", domain="nonnegative") for k, v in TCL_RESIDUAL.items()]
    individuals = [
        individual("BETA_i", "1/d", mul(fx("BETA"), exp_eta("ETA_BETA"))),
        individual("DELTA_i", "1/d", mul(fx("DELTA"), exp_eta("ETA_DELTA"))),
        individual("PT0_i", "1/d", fx("PT0")),
        individual("CLEAR_i", "1/d", fx("CLEAR")),
        individual("W0_i", "1", log(div(fx("V0"), const(TCL_V_REF)))),
    ]
    tau, iota, w = st("TAU"), st("IOTA"), st("W")
    infection = mul(ind("BETA_i"), tau, const(TCL_V_REF), {"op": "exp", "arg": w})
    component = {
        "kind": "generic_ode",
        "id": "TCL",
        "compartments": ["TAU", "IOTA", "W"],
        "derivatives": [
            neg(infection),
            add(mul(const(TCL_I_SCALE), infection), neg(mul(ind("DELTA_i"), iota))),
            add(mul(div(ind("PT0_i"), const(TCL_I_SCALE * TCL_V_REF)), iota, {"op": "exp", "arg": neg(w)}),
                neg(ind("CLEAR_i"))),
        ],
        # The grammar requires a route; the design has no dose (the infection starts from V0).
        "dosing": {"mode": "routes", "iv": {"compartment": "IOTA"}},
        "initial_state": {"TAU": {"source": "literal", "value": 1.0},
                          "W": {"source": "individual", "id": "W0_i"}},
    }
    interface = {"inputs": [], "outputs": [{"id": "LOG10V", "expression": div(add(w, const(math.log(TCL_V_REF))), const(LN10))}]}
    endpoints = [
        {"id": "LOG10_VIRAL_LOAD", "component": "TCL", "prediction": {"output": {"id": "LOG10V"}},
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_LOG10V"}},
    ]
    random_effects = [{"id": "IIV", "effects": ["ETA_BETA", "ETA_DELTA"], "covariance": TCL_OMEGA}]
    return package("global_start_target_cell_limited", parameters, random_effects, individuals, component,
                   endpoints, interface)


def tcl_design():
    return [{"arm": "untreated", "subjects": 30, "doses": [],
             "observations": [(t, "LOG10_VIRAL_LOAD") for t in TCL_TIMES]}]


# ----------------------------------------------------------------------------------------- Emax turnover
# Oral one-compartment PK (first-order absorption) driving an indirect response with stimulated loss
# (Dayneka, Garg & Jusko 1993, model IV): dR/dt = KOUT R0 - KOUT (1 + EMAX C / (EC50 + C)) R, R(0) = R0.
# Time in h, dose in mg, C = A_central / V in mg/L. KA / k = 5, so the flip-flop partner (KA' = k, V' = CL / KA)
# lies inside the search box (a factor 5 from the truth in KA and V) rather than on its corner.
EMAX_TRUTH = {"KA": 0.5, "CL": 1.0, "V": 10.0, "R0": 100.0, "KOUT": 0.2, "EMAX": 3.0, "EC50": 2.0}
EMAX_RESIDUAL = {"PROP_CP": 0.1, "PROP_R": 0.05}
EMAX_OMEGA = [[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.09]]
EMAX_DOSES = [10.0, 50.0, 250.0]  # mg: Cmax about 0.4, 2 and 10 EC50
EMAX_TIMES = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0, 72.0]


def emax_model():
    units = {"KA": "1/h", "CL": "L/h", "V": "L", "R0": "1", "KOUT": "1/h", "EMAX": "1", "EC50": "mg/L"}
    parameters = [parameter(k, v, units[k]) for k, v in EMAX_TRUTH.items()]
    parameters += [parameter(k, v, "1", role="residual", domain="nonnegative") for k, v in EMAX_RESIDUAL.items()]
    individuals = [
        individual("KA_i", "1/h", fx("KA")),
        individual("CL_i", "L/h", mul(fx("CL"), exp_eta("ETA_CL"))),
        individual("V_i", "L", mul(fx("V"), exp_eta("ETA_V"))),
        individual("R0_i", "1", mul(fx("R0"), exp_eta("ETA_R0"))),
        individual("KOUT_i", "1/h", fx("KOUT")),
        individual("EMAX_i", "1", fx("EMAX")),
        individual("EC50_i", "mg/L", fx("EC50")),
    ]
    depot, central, resp = st("DEPOT"), st("CENTRAL"), st("RESPONSE")
    conc = div(central, ind("V_i"))
    effect = div(mul(ind("EMAX_i"), conc), add(ind("EC50_i"), conc))
    component = {
        "kind": "generic_ode",
        "id": "PKPD",
        "compartments": ["DEPOT", "CENTRAL", "RESPONSE"],
        "derivatives": [
            neg(mul(ind("KA_i"), depot)),
            add(mul(ind("KA_i"), depot), neg(mul(div(ind("CL_i"), ind("V_i")), central))),
            add(mul(ind("KOUT_i"), ind("R0_i")), neg(mul(ind("KOUT_i"), add(const(1.0), effect), resp))),
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "DEPOT"}},
        "initial_state": {"RESPONSE": {"source": "individual", "id": "R0_i"}},
    }
    interface = {"inputs": [], "outputs": [{"id": "CP", "expression": conc}]}
    endpoints = [
        {"id": "CONCENTRATION", "component": "PKPD", "prediction": {"output": {"id": "CP"}},
         "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_CP"}},
        {"id": "RESPONSE_OBS", "component": "PKPD", "prediction": {"compartment": {"id": "RESPONSE"}},
         "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_R"}},
    ]
    random_effects = [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_R0"], "covariance": EMAX_OMEGA}]
    return package("global_start_emax_turnover", parameters, random_effects, individuals, component, endpoints,
                   interface)


def emax_design():
    arms = []
    for dose in EMAX_DOSES:
        arms.append({"arm": f"oral_{dose:g}_mg", "subjects": 10,
                     "doses": [{"time": 0.0, "administration": "extravascular", "amount": dose}],
                     "observations": [(t, e) for t in EMAX_TIMES for e in ("CONCENTRATION", "RESPONSE_OBS")]})
    return arms


# ------------------------------------------------------------------------------------------- events
def design_events(arms):
    """The design as an event document: every observation a placeholder the simulator replaces."""
    records, row, subject = [], 0, 0
    for arm in arms:
        for _ in range(arm["subjects"]):
            subject += 1
            sid = f"s{subject:02d}"
            for dose in arm["doses"]:
                records.append({"subject": sid, "time": dose["time"], "order": 0, "source_row": row, "kind": "dose",
                                "administration": dose["administration"], "amount": dose["amount"]})
                row += 1
            for t, endpoint in arm["observations"]:
                records.append({"subject": sid, "time": t, "order": None, "source_row": row, "endpoint": endpoint,
                                "kind": "observation", "value": 1.0})
                row += 1
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


def run(args, log=None, timeout=3600):
    """Run the binary; returns (stdout, wall seconds). A non-zero exit raises with stderr."""
    start = time.monotonic()
    done = subprocess.run([str(MANTRA), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    wall = time.monotonic() - start
    if log is not None:
        log.write_bytes((done.stderr or "").encode())
    if done.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(map(str, args))} failed ({done.returncode}):\n{done.stderr[-4000:]}")
    return done.stdout, wall


# -------------------------------------------------------------------------------------------- fixtures
# name -> model builder, design builder, simulation seed, censoring (None, or the endpoint's LLOQ on its own
# scale). The censored viral fixture is the uncensored one's simulated data with every value below the LLOQ
# written as a censored record: one simulation, two record treatments.
FIXTURE_SPECS = {
    "full_tmdd": {"model": tmdd_model, "design": tmdd_design, "seed": 2026103061, "data_from": None,
                  "lloq": None},
    "tcl_viral": {"model": tcl_model, "design": tcl_design, "seed": 2026103062, "data_from": None,
                  "lloq": None},
    "tcl_viral_censored": {"model": tcl_model, "design": tcl_design, "seed": None, "data_from": "tcl_viral",
                           "lloq": {"LOG10_VIRAL_LOAD": TCL_LLOQ_LOG10}},
    "emax_turnover": {"model": emax_model, "design": emax_design, "seed": 2026103063, "data_from": None,
                      "lloq": None},
}
TRUTHS = {
    "full_tmdd": {"theta": TMDD_TRUTH, "residual": TMDD_RESIDUAL, "omega": TMDD_OMEGA,
                  "omega_effects": ["ETA_KEL", "ETA_KSYN"]},
    "tcl_viral": {"theta": TCL_TRUTH, "residual": TCL_RESIDUAL, "omega": TCL_OMEGA,
                  "omega_effects": ["ETA_BETA", "ETA_DELTA"], "fixed": {"T0": TCL_T0}},
    "tcl_viral_censored": {"theta": TCL_TRUTH, "residual": TCL_RESIDUAL, "omega": TCL_OMEGA,
                           "omega_effects": ["ETA_BETA", "ETA_DELTA"], "fixed": {"T0": TCL_T0}},
    "emax_turnover": {"theta": EMAX_TRUTH, "residual": EMAX_RESIDUAL, "omega": EMAX_OMEGA,
                      "omega_effects": ["ETA_CL", "ETA_V", "ETA_R0"]},
}


def fixture_paths(name):
    return FIXTURES / f"{name}.model.json", FIXTURES / f"{name}.events.json"


def simulated_events(design, sim_report):
    """The design with each observation's value replaced by its simulated observation (matched by row)."""
    simulated = {}
    for record in sim_report["records"]:
        if record["replicate"] == 0 and record.get("record_state") == "observed":
            simulated[record["source_row"]] = record["simulated_observation"]
    events = json.loads(json.dumps(design))
    for record in events["records"]:
        if record["kind"] == "observation":
            record["value"] = simulated[record["source_row"]]
    return events


def censor(events, lloq):
    """Every observation of an endpoint with an LLOQ whose value is below it becomes a censored record."""
    out = json.loads(json.dumps(events))
    counts = {}
    for record in out["records"]:
        limit = lloq.get(record.get("endpoint")) if record["kind"] == "observation" else None
        if limit is None:
            continue
        tally = counts.setdefault(record["endpoint"], {"observed": 0, "censored": 0})
        if record["value"] < limit:
            record.pop("value")
            record["kind"] = "censored_observation"
            record["lloq"] = limit
            tally["censored"] += 1
        else:
            tally["observed"] += 1
    return out, counts


def build_fixtures(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "mantra.global-start-fixtures/v1alpha1", "issue": 306, "stage": "C8",
                "generator": "validation/global_start/generate_fixtures.py", "simulator": "mantra simulate --seed",
                "fixtures": {}}
    events_by_name = {}
    for name, spec in FIXTURE_SPECS.items():
        model_path, events_path = fixture_paths(name)
        write_json(model_path, spec["model"]())
        design = design_events(spec["design"]())
        entry = {"model": model_path.relative_to(ROOT).as_posix(), "events": events_path.relative_to(ROOT).as_posix()}
        if spec["data_from"] is None:
            design_path = scratch / f"{name}.design.events.json"
            sim_path = scratch / f"{name}.simulation.json"
            write_json(design_path, design)
            _, wall = run(["simulate", model_path, design_path, "--seed", spec["seed"], "--threads", 1,
                           "--output", sim_path])
            events = simulated_events(design, json.loads(sim_path.read_text()))
            entry.update({"seed": spec["seed"], "simulation": "mantra simulate --seed (random effects and residual "
                          "noise drawn, ChaCha8, one thread)"})
            print(f"simulated {name} in {wall:.2f} s", flush=True)
        else:
            events = events_by_name[spec["data_from"]]
            entry.update({"seed": FIXTURE_SPECS[spec["data_from"]]["seed"], "data_from": spec["data_from"]})
        if spec["lloq"] is not None:
            events, counts = censor(events, spec["lloq"])
            entry["censoring"] = {"lloq": spec["lloq"], "counts": counts}
        events_by_name[name] = events
        write_json(events_path, events)
        records = events["records"]
        entry["design"] = {
            "subjects": len({r["subject"] for r in records}),
            "arms": [{"arm": a["arm"], "subjects": a["subjects"], "doses": a["doses"],
                      "observation_times": sorted({t for t, _ in a["observations"]}),
                      "endpoints": sorted({e for _, e in a["observations"]})} for a in spec["design"]()],
            "records_by_kind": {k: sum(1 for r in records if r["kind"] == k) for k in sorted({r["kind"] for r in records})},
        }
        entry["truth"] = TRUTHS[name]
        entry["sha256"] = {"model": sha256(model_path), "events": sha256(events_path)}
        manifest["fixtures"][name] = entry
        print(f"fixture {name}: {entry['design']['records_by_kind']}", flush=True)
    write_json(FIXTURES / "fixtures.json", manifest)
    return manifest


# -------------------------------------------------------------------------------- identifiability requests
# Declared once for every fixture: the cutoffs are the repository's calibration defaults, written out so the
# report and this script say the same thing; the ensemble and the probe search the comparison's box.
THRESHOLDS = {"null": {"absolute": 0.0, "relative": 1e-10}, "weak": {"absolute": 0.0, "relative": 1e-4}}
AUDIT_POINTS = 32
AUDIT_SEED = 2026103001
PROBE = {"starts": 64, "seed": 2026103002, "chart_radius": SEARCH_BOX_CHART_RADIUS, "discrepancy_tolerance": 0.01,
         "min_separation": 0.5, "cluster_radius": 0.1, "barrier_ratio": 5.0, "max_iterations": 300,
         "verification_points": 40, "inner_solver": "levenberg_marquardt"}
MONTE_CARLO = {"kind": "monte_carlo_expected_fim", "samples": 200, "seed": 2026103003, "interval_half_width_se": 2.0}
# An exception (an audited point not locally identified) is harmless to the campaign only where its predictions
# are far from the truth's: there it is a region the data rule out, whose flat directions say where a search
# will struggle. One that predicts the design within a residual standard deviation (RMS, eta = 0) would be a
# near-equivalent region the data could not tell from the truth, and fails the check.
EXCEPTION_MIN_RMS_DISCREPANCY = 1.0
# The recovery check: every estimated coordinate within this many of its own standard errors of the truth.
RECOVERY_MAX_Z = 3.0


def tcl_decay_exchange_point():
    """The truth with delta and c exchanged and V0 rescaled so the growing mode of the early, linear phase keeps its
    amplitude: with iota(0) = 0, V = A e^(r1 t) + B e^(r2 t), A = V0 (-c - r2) / (r1 - r2), and r1, r2 (the roots of
    (r + delta)(r + c) = beta PT0) are symmetric in delta and c, so V0' = V0 (c + r2) / (delta + r2)."""
    t = TCL_TRUTH
    disc = math.sqrt((t["DELTA"] - t["CLEAR"]) ** 2 + 4.0 * t["BETA"] * t["PT0"])
    r2 = (-(t["DELTA"] + t["CLEAR"]) - disc) / 2.0
    v0 = t["V0"] * (t["CLEAR"] + r2) / (t["DELTA"] + r2)
    return {"kind": "explicit", "label": "decay_rate_exchange",
            "coordinates": [{"target": {"kind": "parameter", "id": "DELTA"}, "value": {"chart": math.log(t["CLEAR"])}},
                            {"target": {"kind": "parameter", "id": "CLEAR"}, "value": {"chart": math.log(t["DELTA"])}},
                            {"target": {"kind": "parameter", "id": "V0"}, "value": {"chart": math.log(v0)}}]}


def emax_flip_flop_point():
    """The flip-flop partner of the truth: KA' = CL / V and V' = CL / KA (k' = KA), every other value unchanged."""
    t = EMAX_TRUTH
    return {"kind": "explicit", "label": "flip_flop",
            "coordinates": [{"target": {"kind": "parameter", "id": "KA"}, "value": {"chart": math.log(t["CL"] / t["V"])}},
                            {"target": {"kind": "parameter", "id": "V"}, "value": {"chart": math.log(t["CL"] / t["KA"])}}]}


# Points audited beyond the Sobol' ensemble: a known discrete alternative of the fixture, if it has one.
EXTRA_POINTS = {"tcl_viral": [tcl_decay_exchange_point], "tcl_viral_censored": [tcl_decay_exchange_point],
                "emax_turnover": [emax_flip_flop_point]}


def identifiability_requests(name):
    """[(label, request)] for a fixture; the censored one adds the Monte Carlo operator, which scores its tails."""
    extra = [make() for make in EXTRA_POINTS.get(name, [])]
    points = [{"kind": "anchor"}, *extra,
              {"kind": "sobol_ensemble", "count": AUDIT_POINTS, "seed": AUDIT_SEED,
               "chart_radius": SEARCH_BOX_CHART_RADIUS}]
    base = {"schema_version": "mantra.identifiability-request/v1alpha2", "mode": "pre_fit_design",
            "operator": {"kind": "eta_zero_expected_fim"}, "thresholds": THRESHOLDS, "evaluation_points": points,
            "ambiguity_probe": PROBE}
    if FIXTURE_SPECS[name]["lloq"] is None:
        return [("eta_zero_expected_fim", base)]
    approximation = dict(base, censoring="treat_as_observed_design_approximation")
    monte_carlo = {"schema_version": "mantra.identifiability-request/v1alpha2", "mode": "pre_fit_design",
                   "operator": MONTE_CARLO, "thresholds": THRESHOLDS,
                   "evaluation_points": [{"kind": "anchor"}, *extra]}
    return [("monte_carlo_expected_fim", monte_carlo),
            ("eta_zero_expected_fim_censored_as_observed", approximation)]


# --------------------------------------------------------------------------------------- discrepancy at a point
def residual_sd(model, endpoint, prediction):
    sm = model["scientific_model"]
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    likelihood = next(e for e in sm["endpoints"] if e["id"] == endpoint)["likelihood"]
    if likelihood["kind"] == "additive_normal":
        return values[likelihood["sigma_add"]]
    if likelihood["kind"] == "proportional_normal":
        return values[likelihood["sigma_prop"]] * abs(prediction)
    raise ValueError(f"no residual SD rule for {likelihood['kind']}")


def eta_zero_predictions(model, events_path, scratch, tag):
    model_path = scratch / f"{tag}.model.json"
    out = scratch / f"{tag}.predictions.json"
    write_json(model_path, model)
    run(["simulate", model_path, events_path, "--no-random-effects", "--no-residual-noise", "--threads", 1,
         "--output", out])
    return {r["source_row"]: r["prediction"] for r in json.loads(out.read_text())}


def rms_discrepancy(name, natural_values, scratch, tag, reference):
    """RMS over the design's observed records of (prediction - truth's) / residual SD at the truth, at eta = 0."""
    model_path, events_path = fixture_paths(name)
    model = json.loads(model_path.read_text())
    endpoint_of = {r["source_row"]: r["endpoint"] for r in json.loads(events_path.read_text())["records"]
                   if r["kind"] in ("observation", "censored_observation")}
    for p in model["scientific_model"]["parameters"]:
        if p["id"] in natural_values:
            p["value"] = natural_values[p["id"]]
    try:
        predicted = eta_zero_predictions(model, design_path_for(name, scratch), scratch, tag)
    except RuntimeError as error:
        return None, str(error).splitlines()[-1][:300]
    truth_model = json.loads(model_path.read_text())
    total, n = 0.0, 0
    for row, endpoint in endpoint_of.items():
        if row not in predicted or not math.isfinite(predicted[row]):
            return None, f"no finite prediction at source row {row}"
        sd = residual_sd(truth_model, endpoint, reference[row])
        total += ((predicted[row] - reference[row]) / sd) ** 2
        n += 1
    return math.sqrt(total / n), None


def design_path_for(name, scratch):
    """The fixture's records as a design with every record observed (censored ones too), for predictions."""
    path = scratch / f"{name}.prediction-design.events.json"
    if not path.exists():
        events = json.loads(fixture_paths(name)[1].read_text())
        for r in events["records"]:
            if r["kind"] == "censored_observation":
                r.pop("lloq")
                r["kind"] = "observation"
                r["value"] = 1.0
        write_json(path, events)
    return path


# ------------------------------------------------------------------------------------ regimes at a point
def tmdd_regime(v):
    r0 = v["KSYN"] / v["KDEG"]
    binding = v["KON"] * r0 * TMDD_TIMES[0]
    derived = {"R0": r0, "KD": v["KOFF"] / v["KON"], "KSS": (v["KOFF"] + v["KINT"]) / v["KON"],
               "kon_R0_per_h": v["KON"] * r0, "binding_equilibrations_before_first_sample": binding}
    if binding >= 5.0:
        label = ("rapid binding: kon R0 x first sample >= 5, so binding has equilibrated before the first sample "
                 "and kon and koff enter mostly through KD (the quasi-steady-state limit)")
    else:
        label = "binding resolved by the design"
    return label, derived


def tcl_regime(v):
    beta, delta, pt0, c = v["BETA"], v["DELTA"], v["PT0"], v["CLEAR"]
    r0 = beta * pt0 / (delta * c)
    growth = (-(delta + c) + math.sqrt((delta - c) ** 2 + 4.0 * beta * pt0)) / 2.0
    derived = {"R0": r0, "early_growth_rate_per_d": growth, "growth_by_first_sample": growth * TCL_TIMES[0]}
    if r0 <= 1.0:
        label = "no outbreak (R0 <= 1): the viral load only decays, so beta and PT0 enter mostly as their product"
    elif growth < 1.0:
        label = "slow outbreak (early growth below 1/d): the target-cell depletion that separates beta from PT0 is barely reached"
    elif growth * TCL_TIMES[0] >= 10.0:
        label = "peak before the first sample (growth x first sample >= 10): V0 is not seen"
    else:
        label = "outbreak within the design"
    return label, derived


def emax_regime(v):
    k = v["CL"] / v["V"]
    ka = v["KA"]
    tmax = math.log(ka / k) / (ka - k) if abs(ka - k) > 1e-12 else 1.0 / k
    cmax = [d / v["V"] * ka / (ka - k) * (math.exp(-k * tmax) - math.exp(-ka * tmax)) if abs(ka - k) > 1e-12
            else d / v["V"] * k * tmax * math.exp(-k * tmax) for d in EMAX_DOSES]
    derived = {"k_el_per_h": k, "KA_over_k": ka / k, "KOUT_over_k": v["KOUT"] / k,
               "cmax_over_ec50_by_dose": [c / v["EC50"] for c in cmax]}
    if max(derived["cmax_over_ec50_by_dose"]) < 0.5:
        label = "every dose below EC50: EMAX and EC50 enter mostly as EMAX / EC50 (the linear limit)"
    elif min(derived["cmax_over_ec50_by_dose"]) > 5.0:
        label = "every dose saturating: EC50 is barely seen"
    elif 0.5 < ka / k < 2.0:
        label = "absorption and elimination rates close (near the flip-flop point)"
    else:
        label = "concentration range spans EC50"
    return label, derived


REGIME = {"full_tmdd": tmdd_regime, "tcl_viral": tcl_regime, "tcl_viral_censored": tcl_regime,
          "emax_turnover": emax_regime}


# ----------------------------------------------------------------------------------------------- the gate
def point_summary(point):
    spectrum = point.get("spectrum") or {}
    eig = spectrum.get("eigenvalues") or []
    return {
        "index": point["index"], "source": point.get("source"), "state": point.get("state"),
        "status": point.get("status"), "numerical_rank": spectrum.get("numerical_rank"),
        "null_dimension": spectrum.get("null_dimension"), "weak_dimension": spectrum.get("weak_dimension"),
        "smallest_over_largest_eigenvalue": (eig[-1] / eig[0]) if eig else None,
    }


def exceptions_of(name, report, scratch, label, reference):
    """Every audited point not locally identified, with its deficient directions, regime and distance from the data."""
    out = []
    anchor = report["points"][0]["coordinates"]
    for point in report["points"]:
        if point.get("state") == "locally_identified_at_tested_points":
            continue
        values = {d["name"]: d["value"] for d in point["natural_values"]}
        regime, derived = REGIME[name](values)
        spectrum = point.get("spectrum")
        directions = []
        if spectrum:
            lam = spectrum["eigenvalues"][0]
            for d in spectrum["directions"]:
                if d["class"] != "informed":
                    directions.append({"class": d["class"], "eigenvalue_over_largest": d["eigenvalue"] / lam,
                                       "loadings": d["loadings"]})
        rms, error = rms_discrepancy(name, values, scratch, f"{name}.{label}.point{point['index']}", reference)
        justified = rms is not None and rms >= EXCEPTION_MIN_RMS_DISCREPANCY
        out.append({
            "index": point["index"], "source": point.get("source"), "state": point.get("state"),
            "status": point.get("status"), "error": point.get("error"),
            "chart_offset_from_truth": {lab: c - a for lab, c, a in
                                        zip(point["coordinate_labels"], point["coordinates"], anchor)},
            "deficient_directions": directions, "regime": regime, "derived": derived,
            "eta_zero_rms_discrepancy_residual_sd": rms, "discrepancy_error": error,
            "justified": justified,
            "justification": (f"predicts the design {rms:.3g} residual SD (RMS, eta = 0) from the truth: a region the "
                              f"data rule out ({regime})" if justified else
                              "UNJUSTIFIED: " + (error or f"predicts the design within {rms:.3g} residual SD of the truth")),
        })
    return out


def probe_summary(report):
    probe = report.get("ambiguity_probe")
    if not probe:
        return None
    keys = ("starts_requested", "starts_too_close", "starts_run", "converged_to_reference",
            "converged_elsewhere_not_equivalent", "stationary_non_equivalent", "not_converged", "failed",
            "not_converged_by_reason", "solver", "discrepancy_tolerance")
    summary = {k: probe.get(k) for k in keys}
    summary["candidates"] = [{k: c.get(k) for k in ("kind", "coordinate_labels", "coordinates", "natural_values",
                                                     "separation", "design_discrepancy", "dense_max_discrepancy",
                                                     "segment_barrier", "starts_converging_here",
                                                     "at_search_box_boundary")} for c in probe["candidates"]]
    return summary


def run_identifiability(name, scratch):
    model_path, events_path = fixture_paths(name)
    truth_reference = eta_zero_predictions(json.loads(model_path.read_text()), design_path_for(name, scratch),
                                           scratch, f"{name}.truth")
    runs = []
    for label, request in identifiability_requests(name):
        request_path = scratch / f"{name}.{label}.request.json"
        report_path = scratch / f"{name}.{label}.report.json"
        write_json(request_path, request)
        _, wall = run(["identifiability", model_path, events_path, "--request", request_path, "--output", report_path],
                      log=scratch / f"{name}.{label}.stderr")
        report = json.loads(report_path.read_text())
        exceptions = exceptions_of(name, report, scratch, label, truth_reference)
        runs.append({"label": label, "request": request, "wall_seconds": round(wall, 2),
                     "state": report["state"], "status": report["status"],
                     "denominators": report["denominators"],
                     "points": [point_summary(p) for p in report["points"]],
                     "exceptions": exceptions, "probe": probe_summary(report), "report": report})
        print(f"identifiability {name} {label}: {report['state']} in {wall:.1f} s, "
              f"{len(exceptions)} exception(s)", flush=True)
    return runs


def coordinate_truth(name, labels):
    """The truth in the fit's chart coordinates (log for positive parameters, log-Cholesky for Omega)."""
    truth = TRUTHS[name]
    out = {}
    values = dict(truth["theta"], **truth["residual"])
    for lab in labels:
        if lab.startswith("log_"):
            out[lab] = math.log(values[lab[4:]])
    omega = truth["omega"]
    n = len(omega)
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = omega[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            chol[i][j] = math.sqrt(s) if i == j else s / chol[j][j]
    for lab in labels:
        if lab.startswith("omega_log_cholesky_"):
            i, j = map(int, lab.rsplit("_", 2)[-2:])
            out[lab] = math.log(chol[i][j]) if i == j else chol[i][j]
    return out


def run_recovery(name, scratch):
    model_path, events_path = fixture_paths(name)
    fit_path = scratch / f"{name}.fit.json"
    _, wall = run(["fit", model_path, events_path, "--output", fit_path], log=scratch / f"{name}.fit.stderr")
    fit = json.loads(fit_path.read_text())
    unc = fit.get("uncertainty") or {}
    spectrum = unc.get("metric_spectrum") or {}
    labels = spectrum.get("parameters") or []
    truth = coordinate_truth(name, labels)
    summaries = unc.get("parameter_summaries") or []
    estimates = []
    for lab, s in zip(labels, summaries):
        coordinate = s["coordinate"]
        sd = coordinate.get("standard_deviation")
        t = truth.get(lab)
        z = (coordinate["estimate"] - t) / sd if (t is not None and sd) else None
        estimates.append({"coordinate": lab, "parameter": s["descriptor"]["parameter"], "truth": t,
                          "estimate": coordinate["estimate"], "standard_error": sd, "z": z,
                          "natural_estimate": s["natural"]["estimate"],
                          "relative_standard_error_percent": s.get("relative_standard_error_percent")})
    qualification = unc.get("qualification") or {}
    checks = {
        "converged": bool(fit.get("converged")),
        "uncertainty_qualified": bool(qualification.get("qualified")),
        "metric_full_rank": spectrum.get("numerical_rank") == len(labels) and len(labels) > 0,
        "no_ridge": spectrum.get("effective_relative_ridge") == 0.0,
        "metric_positive_definite": spectrum.get("outcome") == "positive_definite",
        "every_coordinate_within_tolerance": bool(estimates) and all(
            e["z"] is not None and abs(e["z"]) <= RECOVERY_MAX_Z for e in estimates),
    }
    summary = {
        "fixture": name, "command": f"mantra fit {model_path.relative_to(ROOT).as_posix()} "
                                    f"{events_path.relative_to(ROOT).as_posix()} --output FIT",
        "start": "the package's own values, which are the simulation truth", "optimizer": fit.get("optimizer"),
        "objective_name": (fit.get("population_evaluation") or {}).get("objective_name"),
        "objective": fit.get("objective"), "converged": fit.get("converged"),
        "iterations": len(fit.get("iterations") or []), "wall_seconds": round(wall, 2),
        "tolerance": f"|estimate - truth| <= {RECOVERY_MAX_Z} standard errors in every chart coordinate",
        "metric_spectrum": {k: spectrum.get(k) for k in ("operator", "numerical_rank", "condition_number",
                                                         "positive", "negative", "numerically_zero",
                                                         "effective_relative_ridge", "attempts", "outcome")},
        "qualification": qualification, "boundary_diagnostics": fit.get("boundary_diagnostics"),
        "estimates": estimates, "checks": checks, "pass": all(checks.values()),
    }
    print(f"recovery {name}: converged={fit.get('converged')} qualified={qualification.get('qualified')} "
          f"max|z|={max((abs(e['z']) for e in estimates if e['z'] is not None), default=float('nan')):.2f} "
          f"in {wall:.1f} s", flush=True)
    return summary, fit


# Known discrete symmetries a probe candidate may be explained by; an unexplained candidate fails the probe check.
def tcl_decay_exchange(candidate, truth):
    """The exchange of the infected-cell and virion decay rates (delta <-> c), V0 rescaled to keep the growing mode."""
    c = {d["name"]: d["value"] for d in candidate["natural_values"]}
    t = truth["theta"]
    close = lambda a, b: abs(math.log(a / b)) < 0.05  # noqa: E731
    return (close(c["DELTA"], t["CLEAR"]) and close(c["CLEAR"], t["DELTA"]) and close(c["BETA"], t["BETA"])
            and close(c["PT0"], t["PT0"]))


def emax_flip_flop(candidate, truth):
    """Absorption and elimination exchanged (KA' = CL / V, CL / V' = KA), V scaled by k / KA; the response is driven
    by the concentration alone, so it cannot tell the two apart either."""
    c = {d["name"]: d["value"] for d in candidate["natural_values"]}
    t = truth["theta"]
    close = lambda a, b: abs(math.log(a / b)) < 0.05  # noqa: E731
    same = all(close(c[k], t[k]) for k in ("CL", "R0", "KOUT", "EMAX", "EC50"))
    return same and close(c["KA"], t["CL"] / t["V"]) and close(c["CL"] / c["V"], t["KA"])


KNOWN_SYMMETRIES = {
    "emax_turnover": [("flip_flop", emax_flip_flop)],
    "tcl_viral": [("decay_rate_exchange", tcl_decay_exchange)],
    "tcl_viral_censored": [("decay_rate_exchange", tcl_decay_exchange)],
}


def assess(name, runs, recovery):
    truth = TRUTHS[name]
    # Local check: the operator that scores the fixture's records exactly is the primary one (the Monte Carlo
    # operator where there are censored records); a design approximation is reported beside it.
    primary = runs[0]
    reasons, ok = [], True
    for r in runs:
        anchor = r["points"][0]
        if anchor["state"] != "locally_identified_at_tested_points":
            ok = False
            reasons.append(f"{r['label']}: the truth is {anchor['state']}")
        bad = [e for e in r["exceptions"] if not e["justified"]]
        if bad:
            ok = False
            reasons.append(f"{r['label']}: {len(bad)} unjustified exception(s): points "
                           + ", ".join(str(e["index"]) for e in bad))
        reasons.append(f"{r['label']}: truth locally identified; {len(r['points']) - 1} audited point(s), "
                       f"{len(r['exceptions'])} exception(s), every one "
                       + ("justified" if not bad else "NOT justified")
                       + f" (predictions >= {EXCEPTION_MIN_RMS_DISCREPANCY} residual SD from the truth's)")
    local = {"pass": ok, "primary_operator": primary["label"], "reasons": reasons,
             "weak_cutoff_relative": THRESHOLDS["weak"]["relative"], "null_cutoff_relative": THRESHOLDS["null"]["relative"]}
    # Probe check.
    probe_run = next(r for r in runs if r["probe"] is not None)
    probe = probe_run["probe"]
    basins = [{"basin": "truth", "natural_values": dict(truth["theta"])}]
    probe_ok, probe_reasons = True, []
    for c in probe["candidates"]:
        if c["kind"] == "connected_continuum":
            probe_ok = False
            probe_reasons.append("a connected continuum was found")
            continue
        match = [label for label, rule in KNOWN_SYMMETRIES.get(name, []) if rule(c, truth)]
        if c.get("at_search_box_boundary"):
            probe_ok = False
            probe_reasons.append(f"a separated alternative ({match[0] if match else 'unexplained'}) on the search "
                                 "box boundary: the reference basin set would have a basin the box cuts")
            continue
        if match:
            basins.append({"basin": match[0], "natural_values": {d["name"]: d["value"] for d in c["natural_values"]},
                           "design_discrepancy": c["design_discrepancy"], "separation": c["separation"]})
            probe_reasons.append(f"separated alternative explained by the {match[0]} symmetry: joins the reference "
                                 f"basin set (design discrepancy {c['design_discrepancy']:.3g} residual SD)")
        else:
            probe_ok = False
            probe_reasons.append("an unexplained separated alternative: the design must change")
    converged = probe["converged_to_reference"] + sum(c["starts_converging_here"] or 0 for c in probe["candidates"])
    probe_reasons.append(f"{probe['starts_run']} starts run: {probe['converged_to_reference']} to the truth, "
                         f"{converged - probe['converged_to_reference']} to an alternative, "
                         f"{probe['not_converged']} not converged, {probe['failed']} failed, "
                         f"{probe['stationary_non_equivalent']} stationary non-equivalent")
    if not probe["candidates"]:
        probe_reasons.append("no separated alternative and no connected continuum found")
    ambiguity = {"pass": probe_ok, "reasons": probe_reasons, "reference_basin_set": basins}
    rec = {"pass": recovery["pass"], "checks": recovery["checks"],
           "reasons": [f"{k}: {v}" for k, v in recovery["checks"].items()]
           + [f"max |z| = {max(abs(e['z']) for e in recovery['estimates']):.2f} (tolerance {RECOVERY_MAX_Z})"]}
    return {"local": local, "ambiguity_probe": ambiguity, "recovery": rec}


def structural_check(name, structural):
    """Cited in IDENTIFIABILITY.md; the SymPy rank of the fixture's own outputs is recorded beside the citation."""
    base = "tcl_viral" if name.startswith("tcl_viral") else name
    cases = [c for c in (structural or {}).get("cases", []) if c["fixture"] == base and "control" not in c["outputs"]]
    if not cases:
        return {"pass": False, "reasons": ["no structural rank recorded: run the structural stage"]}
    ok = all(c["full_rank"] for c in cases)
    reasons = ["the published result is cited in IDENTIFIABILITY.md (external evidence, not a MANTRA claim)"]
    reasons += [f"SymPy Lie-derivative rank {c['rank']} of {len(c['parameters'])} for {c['outputs']}" for c in cases]
    if name == "tcl_viral_censored":
        reasons.append("censoring is a property of the data, not of the noise-free output: the uncensored "
                       "fixture's structural result is the one that applies")
    return {"pass": ok, "reasons": reasons}


def run_gate(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    stamp = provenance(ROOT)
    gate = {"schema": "mantra.global-start-identifiability-gate/v1alpha1", "issue": 306, "stage": "C8",
            **stamp,
            "note": "The fixtures' hashes below are what the comparison harness checks.",
            "binary": str(MANTRA.relative_to(ROOT)) if MANTRA.is_relative_to(ROOT) else str(MANTRA),
            "search_box": {"chart_radius": SEARCH_BOX_CHART_RADIUS,
                           "description": "+/- log(10) around the truth in every structural chart coordinate"},
            "structural": "cited, never claimed by MANTRA: see IDENTIFIABILITY.md",
            "fixtures": {}}
    structural_path = REPORTS / "identifiability_structural.json"
    structural = json.loads(structural_path.read_text()) if structural_path.exists() else None
    for name in FIXTURE_SPECS:
        model_path, events_path = fixture_paths(name)
        start = time.monotonic()
        runs = run_identifiability(name, scratch)
        recovery, fit = run_recovery(name, scratch)
        verdict = assess(name, runs, recovery)
        write_json(REPORTS / f"identifiability_{name}.json", {
            "schema": "mantra.global-start-identifiability/v1alpha1", "fixture": name, **stamp,
            "model": model_path.relative_to(ROOT).as_posix(), "events": events_path.relative_to(ROOT).as_posix(),
            "sha256": {"model": sha256(model_path), "events": sha256(events_path)},
            "exception_rule": (f"an audited point that is not locally identified is justified when its eta = 0 "
                               f"predictions are at least {EXCEPTION_MIN_RMS_DISCREPANCY} residual SD (RMS over the "
                               f"design's records, SD at the truth's prediction) from the truth's"),
            "runs": runs, "verdict": {k: v for k, v in verdict.items() if k != "recovery"}})
        write_json(REPORTS / f"recovery_{name}.json", {"schema": "mantra.global-start-recovery/v1alpha1",
                                                      **stamp, "summary": recovery, "fit": fit})
        checks = {k: v["pass"] for k, v in verdict.items()}
        checks["structural"] = structural_check(name, structural)["pass"]
        gate["fixtures"][name] = {
            "model": model_path.relative_to(ROOT).as_posix(), "events": events_path.relative_to(ROOT).as_posix(),
            "sha256": {"model": sha256(model_path), "events": sha256(events_path)},
            "checks": {"structural": structural_check(name, structural),
                       **{k: {"pass": v["pass"], "reasons": v["reasons"]} for k, v in verdict.items()}},
            "reference_basin_set": verdict["ambiguity_probe"]["reference_basin_set"],
            "pass": all(checks.values()),
            "wall_seconds": round(time.monotonic() - start, 1),
        }
        print(f"gate {name}: {'PASS' if gate['fixtures'][name]['pass'] else 'FAIL'} {checks}", flush=True)
    write_json(REPORTS / "identifiability_gate.json", gate)
    return gate


# ------------------------------------------------------------------------- structural rank (external, SymPy)
def structural_rank_report():
    """The Lie-derivative (Taylor-series) rank test of local structural identifiability, computed with SymPy.

    For each fixture's exact parameterization and observed outputs, the Taylor coefficients of every output at
    t = 0 (the Lie derivatives L_f^k h evaluated at the initial state, one initial state per dose level) are
    differentiated with respect to the parameters, and the rank of that Jacobian is computed exactly at a point
    of rational parameter values near the truth. Full rank there is full generic rank, which is local structural
    identifiability (Pohjanpalo 1978; the observability-identifiability rank criterion, Villaverde et al. 2016).
    It is external evidence computed by SymPy, not a MANTRA result, and says nothing of global uniqueness.
    """
    import sympy as sp
    R = sp.Rational

    def lie_rank(states, f, outputs, initial_states, params, order, point):
        start = time.monotonic()
        rows = []
        for h in outputs:
            lies, L = [h], h
            for _ in range(order):
                L = sum(sp.diff(L, x) * fx_ for x, fx_ in zip(states, f))
                lies.append(L)
            for x0 in initial_states:
                at = dict(zip(states, x0))
                for L in lies:
                    coefficient = L.subs(at)
                    rows.append([sp.diff(coefficient, q).subs(point) for q in params])
        jac = sp.Matrix(rows)
        return {"order": order, "jacobian_shape": list(jac.shape), "rank": int(jac.rank()),
                "parameters": [str(q) for q in params], "seconds": round(time.monotonic() - start, 2)}

    # A rational point near each truth, off any special value.
    def near(values, symbols):
        return {sym: R(int(round(values[k] * 1000)), 1000) + R(1, 97 + 2 * i)
                for i, (k, sym) in enumerate(symbols.items())}

    cases = []
    # Full TMDD, both outputs and free drug alone; C(0) = dose, R(0) = KSYN / KDEG, RC(0) = 0.
    c, r, rc = sp.symbols("C R RC")
    sym = {k: sp.Symbol(k, positive=True) for k in TMDD_TRUTH}
    kel, kon, koff, ksyn, kdeg, kint = (sym[k] for k in TMDD_TRUTH)
    f = [-kel * c - kon * c * r + koff * rc, ksyn - kdeg * r - kon * c * r + koff * rc,
         kon * c * r - (koff + kint) * rc]
    x0 = [[d, ksyn / kdeg, 0] for d in TMDD_DOSES]
    point = near(TMDD_TRUTH, sym)
    cases.append(("full_tmdd", "free drug C and total target R + RC, three IV doses",
                  lie_rank([c, r, rc], f, [c, r + rc], x0, list(sym.values()), 3, point)))
    cases.append(("full_tmdd", "free drug C alone, three IV doses (control: fewer outputs)",
                  lie_rank([c, r, rc], f, [c], x0, list(sym.values()), 5, point)))
    # Target-cell-limited, as written in the fixture (T0 absorbed, V0 estimated; log10 V is a bijection of V).
    tau, iota, v = sp.symbols("tau iota V")
    sym = {k: sp.Symbol(k, positive=True) for k in TCL_TRUTH}
    beta, delta, pt0, clear, v0 = (sym[k] for k in TCL_TRUTH)
    f = [-beta * tau * v, beta * tau * v - delta * iota, pt0 * iota - clear * v]
    scaled = dict(TCL_TRUTH, PT0=TCL_TRUTH["PT0"] / 1e6, BETA=TCL_TRUTH["BETA"] * 1e4)  # magnitudes for the point
    cases.append(("tcl_viral", "viral load, T0 fixed (tau(0) = 1), iota(0) = 0, V(0) = V0 estimated",
                  lie_rank([tau, iota, v], f, [v], [[1, 0, v0]], list(sym.values()), 6, near(scaled, sym))))
    # Control: T0 estimated as well, in the original cell units (T(0) = T0): one more parameter, same output.
    t, i_, t0, p = sp.symbols("T I T0 p", positive=True)
    f = [-beta * t * v, beta * t * v - delta * i_, p * i_ - clear * v]
    point = dict(near(scaled, sym))
    point.update({t0: R(4) + R(1, 61), p: R(1) + R(1, 59)})
    cases.append(("tcl_viral", "control: T0 estimated too (states T, I, V; parameters beta, delta, p, c, V0, T0)",
                  lie_rank([t, i_, v], f, [v], [[t0, 0, v0]], [beta, delta, p, clear, v0, t0], 7, point)))
    # Emax turnover: depot, central amount, response; outputs C = A_c / V and R.
    a, ac, resp = sp.symbols("A_depot A_central R_response")
    sym = {k: sp.Symbol(k, positive=True) for k in EMAX_TRUTH}
    ka, cl, vol, r0, kout, emax, ec50 = (sym[k] for k in EMAX_TRUTH)
    conc = ac / vol
    f = [-ka * a, ka * a - cl / vol * ac, kout * r0 - kout * (1 + emax * conc / (ec50 + conc)) * resp]
    cases.append(("emax_turnover", "concentration and response, three oral doses",
                  lie_rank([a, ac, resp], f, [conc, resp], [[d, 0, r0] for d in EMAX_DOSES], list(sym.values()), 3,
                           near(EMAX_TRUTH, sym))))
    out = {"schema": "mantra.global-start-structural-rank/v1alpha1", "tool": f"sympy {sp.__version__}",
           "method": structural_rank_report.__doc__.strip(), "cases": []}
    for fixture, outputs, result in cases:
        result.update({"fixture": fixture, "outputs": outputs,
                       "full_rank": result["rank"] == len(result["parameters"])})
        out["cases"].append(result)
        print(f"structural {fixture} [{outputs}]: rank {result['rank']} of {len(result['parameters'])}", flush=True)
    write_json(REPORTS / "identifiability_structural.json", out)
    return out


# The comparison's calibration-ladder fixture: Tier 2's schedule carries a literal 0.0 at every observation (the
# ladder substitutes simulated values per replicate), so the comparison fits one dataset simulated from Tier 2's
# truth with a declared seed, on one thread.
TIER2_MODEL = ROOT / "validation" / "calibration_ladder" / "fixtures" / "tier2_1cmt_oral_sparse_truth.model.json"
TIER2_SCHEDULE = ROOT / "validation" / "calibration_ladder" / "fixtures" / "tier2_1cmt_oral_sparse.events.json"
TIER2_SEED = 306


def build_comparison_fixtures(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    sim_path = scratch / "calibration_tier2.simulation.json"
    run(["simulate", TIER2_MODEL, TIER2_SCHEDULE, "--with-variability", "--seed", TIER2_SEED, "--threads", 1,
         "--output", sim_path])
    events = simulated_events(json.loads(TIER2_SCHEDULE.read_text()), json.loads(sim_path.read_text()))
    events_path = FIXTURES / "calibration_tier2.events.json"
    write_json(events_path, events)
    record = {"schema": "mantra.global-start-comparison-fixture/v1alpha1", "issue": 306,
              "model": TIER2_MODEL.relative_to(ROOT).as_posix(), "schedule": TIER2_SCHEDULE.relative_to(ROOT).as_posix(),
              "events": events_path.relative_to(ROOT).as_posix(), "seed": TIER2_SEED,
              "simulation": "mantra simulate --with-variability --seed (random effects and residual noise drawn, "
                            "ChaCha8, one thread)",
              "sha256": {"model": sha256(TIER2_MODEL), "events": sha256(events_path)}}
    write_json(FIXTURES / "calibration_tier2.json", record)
    print(f"comparison fixture calibration_tier2: {record['sha256']['events']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["fixtures", "structural", "gate", "comparison", "all"])
    parser.add_argument("--scratch", type=Path, default=None,
                        help="where intermediate files go (default: a fresh temporary directory)")
    args = parser.parse_args()
    if not MANTRA.exists():
        sys.exit(f"{MANTRA} not found: cargo build --release -p mantra-cli")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="global_start_") as tmp:
        scratch = args.scratch or Path(tmp)
        if args.stage in ("fixtures", "all"):
            build_fixtures(scratch / "fixtures")
        if args.stage in ("structural", "all"):
            structural_rank_report()
        if args.stage in ("gate", "all"):
            run_gate(scratch / "gate")
        if args.stage in ("comparison", "all"):
            build_comparison_fixtures(scratch / "comparison")


if __name__ == "__main__":
    main()
