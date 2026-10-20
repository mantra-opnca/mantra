#!/usr/bin/env python3
"""Issue #14: structure-preserving integration for positive/conservative generic_ode models.

Phase 0 asks whether MANTRA has a problem worth solving: do the production generic_ode steppers
(bdf, auto, tsit45, esdirk34, rodas4, rodas4_jet) leave the admissible set, fail for it, or leave a
cost benefit at a loose tolerance? Phase 1 runs fixture-local positivity-preserving prototypes
(modified Patankar-Euler, MPRK22, MPDeC(3), MPDeC(4) and a Mickens NSFD step) on the same events.

Usage: generic_ode_admissibility.py ROOT [--fixtures a,b] [--workers N] [--skip-objective]

What is admissible is declared here, per fixture, never inferred from a model: which amounts must
stay nonnegative (all of them: every fixture's compartments hold amounts) and which linear
combinations the flow conserves (each fixture carries accumulator states, so its mass balance is an
exact linear invariant). The oracle is SciPy's Radau at rtol 1e-12, checked here against closed
forms (scipy.linalg.expm for the linear fixtures, scipy.special.lambertw for Michaelis-Menten); it
shares no code with MANTRA. MANTRA's side is the `generic_ode_admissibility` example, which prints
raw numbers only.

The predeclared early-stop gate (agreed before any run): a trip on any criterion warrants phase 1.
  (a) an accepted or written-out amount below -10 atol at rtol <= 1e-6;
  (b) a typed solver failure, or a captured subject failure, at a valid coordinate (|eta| <= 4 SD)
      in a run where a right-hand-side evaluation left its domain at a negative amount; or such
      evaluations numbering >= 5% of step attempts. A domain error at an admissible point (an empty
      compartment under `pow`, where the right-hand side itself is undefined) is reported apart:
      no stepper reaches a different point there, so it is not evidence for one;
  (c) at rtol 1e-4 or 1e-5, a run whose prediction error is acceptable (relative <= 1e-4) and whose
      population objective is within 1e-3 of the reference, >= 1.5x cheaper than the same stepper at
      the default 1e-8, yet failing (a) or (b) there.

Writes validation/generic_ode_admissibility/reports/generic_ode_admissibility.json, stamped with
the revision it ran at (issue #279).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.special import lambertw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = Path("validation/generic_ode_admissibility")
BINARY = Path("target/release/examples/generic_ode_admissibility")
RUN_TIMEOUT_SECONDS = 600

METHODS = ["bdf", "auto", "tsit45", "esdirk34", "rodas4", "rodas4_jet"]
ORDERS = ["value_only", "first_order", "second_order", "higher_order"]
RTOLS = [1e-4, 1e-5, 1e-6, 1e-8, 1e-10]
VARIANT_RTOLS = [1e-4, 1e-6, 1e-8]
VARIANT_ORDERS = ["value_only", "second_order"]
DEFAULT_RTOL = 1e-8
LOOSE_RTOLS = (1e-4, 1e-5)
# atol is tied to rtol and the fixture's amount scale: at scale 100 and rtol 1e-8 it is MANTRA's own
# default 1e-10.
ATOL_PER_RTOL_AND_SCALE = 1e-4
NEGATIVE_ATOLS = 10.0  # gate (a): below -10 atol
DOMAIN_SHARE = 0.05  # gate (b)
ACCEPTABLE_RELATIVE_ERROR = 1e-4  # gate (c)
ACCEPTABLE_OBJECTIVE_GAP = 1e-3  # gate (c)
CHEAPER = 1.5  # gate (c)
OMEGA_SD = 0.3  # every fixture's eta: variance 0.09
SCHEMES = ["mpe", "mprk22", "mpdec3", "mpdec4", "nsfd"]
PROTOTYPE_RTOLS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-8]


# ---------------------------------------------------------------------------------------- expressions
def fx(i):
    return {"op": "fixed", "id": i}


def ind(i):
    return {"op": "individual", "id": i}


def st(i):
    return {"op": "state", "id": i}


def num(v):
    return {"op": "constant", "value": v}


def mul(*a):
    return {"op": "multiply", "args": list(a)}


def add(*a):
    return {"op": "add", "args": list(a)}


def neg(a):
    return {"op": "negate", "arg": a}


def div(n, d):
    return {"op": "divide", "numerator": n, "denominator": d}


def pw(b, e):
    return {"op": "pow", "base": b, "exponent": e}


def exp_eta(i):
    return {"op": "exp", "arg": {"op": "random_effect", "id": i}}


def parameter(pid, value, role="structural", domain="positive"):
    return {"id": pid, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role}


def package(model_id, parameters, etas, individual, states, derivatives, observed, likelihood, initial=None):
    component = {"kind": "generic_ode", "id": "PK", "compartments": states, "derivatives": derivatives,
                 "dosing": {"mode": "direct", "dose_compartment": states[0]}}
    if initial:
        component["initial_state"] = initial
    covariance = [[OMEGA_SD ** 2 if i == j else 0.0 for j in range(len(etas))] for i in range(len(etas))]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id, "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": etas, "covariance": covariance}],
            "individual_parameters": individual, "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": observed}},
                           "likelihood": likelihood}],
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


# ------------------------------------------------------------------------------------------- fixtures
class Fixture:
    """One model with its declared admissible set, its oracle right-hand side and its twin's rates.

    `invariants` are `(name, coefficients, synthesis)`: `coefficients . y(t)` equals the amount dosed
    into the coefficient-weighted compartments by `t`, plus `synthesis * t` plus its initial value.
    """

    def __init__(self, name, states, scale, base_times, tail_time, dose_interval, lam):
        self.name, self.states, self.scale = name, states, scale
        self.base_times, self.tail_time, self.dose_interval, self.lam = base_times, tail_time, dose_interval, lam

    def model(self):
        raise NotImplementedError

    def individual(self, eta):
        raise NotImplementedError

    def rhs(self, p):
        raise NotImplementedError

    def initial(self, p):
        return [0.0] * len(self.states)

    def twin_params(self, p):
        raise NotImplementedError

    def invariants(self, p):
        raise NotImplementedError


ADDITIVE = {"kind": "additive_normal", "sigma_add": "SIGMA"}


class Linear2(Fixture):
    def __init__(self, name, k10, k12, k21, tail_time):
        super().__init__(name, ["Central", "Peripheral", "Eliminated"], 100.0,
                         [0.5, 1.0, 2.0, 4.0, 8.0, 12.0], tail_time, 12.0, k10 + k12)
        self.k = {"K10": k10, "K12": k12, "K21": k21}

    def model(self):
        c, p = st("Central"), st("Peripheral")
        k10, k12, k21 = ind("K10_i"), ind("K12_i"), ind("K21_i")
        return package(self.name, [parameter(k, v) for k, v in self.k.items()] + [parameter("SIGMA", 0.5, "residual", "nonnegative")],
                       ["ETA_K10"],
                       [{"id": "K10_i", "unit": {"symbol": "1"}, "expression": mul(fx("K10"), exp_eta("ETA_K10"))},
                        {"id": "K12_i", "unit": {"symbol": "1"}, "expression": fx("K12")},
                        {"id": "K21_i", "unit": {"symbol": "1"}, "expression": fx("K21")}],
                       self.states,
                       [add(neg(mul(add(k10, k12), c)), mul(k21, p)), add(mul(k12, c), neg(mul(k21, p))), mul(k10, c)],
                       "Central", ADDITIVE)

    def individual(self, eta):
        return {"k10": self.k["K10"] * math.exp(eta[0]), "k12": self.k["K12"], "k21": self.k["K21"]}

    def rhs(self, p):
        a = np.array([[-(p["k10"] + p["k12"]), p["k21"], 0.0], [p["k12"], -p["k21"], 0.0], [p["k10"], 0.0, 0.0]])
        return lambda _t, y: a @ y, a

    def twin_params(self, p):
        return p

    def invariants(self, p):
        return [("mass", [1.0, 1.0, 1.0], 0.0)]


class MichaelisMenten(Fixture):
    def __init__(self, ratio):
        vmax = 50.0
        super().__init__(f"mm_vmax_over_km_{ratio:g}", ["Central", "Eliminated"], 100.0,
                         [0.25, 0.5, 1.0, 1.5, 2.0, 3.0], 12.0, 4.0, ratio)
        self.k = {"VMAX": vmax, "KM": vmax / ratio}

    def model(self):
        c = st("Central")
        rate = div(mul(ind("VMAX_i"), c), add(ind("KM_i"), c))
        return package(self.name, [parameter(k, v) for k, v in self.k.items()] + [parameter("SIGMA", 0.5, "residual", "nonnegative")],
                       ["ETA_VMAX"],
                       [{"id": "VMAX_i", "unit": {"symbol": "1"}, "expression": mul(fx("VMAX"), exp_eta("ETA_VMAX"))},
                        {"id": "KM_i", "unit": {"symbol": "1"}, "expression": fx("KM")}],
                       self.states, [neg(rate), rate], "Central", ADDITIVE)

    def individual(self, eta):
        return {"vmax": self.k["VMAX"] * math.exp(eta[0]), "km": self.k["KM"]}

    def rhs(self, p):
        def f(_t, y):
            r = p["vmax"] * y[0] / (p["km"] + y[0])
            return [-r, r]
        return f, None

    def twin_params(self, p):
        return p

    def invariants(self, p):
        return [("mass", [1.0, 1.0], 0.0)]


class Hill(Fixture):
    """Hill elimination with exponent 1.5: `pow` of an amount at or below zero is outside its domain."""

    def __init__(self):
        super().__init__("hill_h_1_5", ["Central", "Eliminated"], 100.0,
                         [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], 48.0, 8.0, 50.0 / 5.0)
        self.k = {"VMAX": 50.0, "KM": 5.0, "H": 1.5}

    def model(self):
        c = st("Central")
        ch = pw(c, fx("H"))
        rate = div(mul(ind("VMAX_i"), ch), add(pw(fx("KM"), fx("H")), ch))
        return package(self.name, [parameter(k, v) for k, v in self.k.items()] + [parameter("SIGMA", 0.5, "residual", "nonnegative")],
                       ["ETA_VMAX"],
                       [{"id": "VMAX_i", "unit": {"symbol": "1"}, "expression": mul(fx("VMAX"), exp_eta("ETA_VMAX"))}],
                       self.states, [neg(rate), rate], "Central", ADDITIVE)

    def individual(self, eta):
        return {"vmax": self.k["VMAX"] * math.exp(eta[0]), "km": self.k["KM"], "h": self.k["H"]}

    def rhs(self, p):
        km_h = p["km"] ** p["h"]

        def f(_t, y):
            # The flow never takes the amount below zero; the oracle's trial points may, and are
            # read at zero there.
            ch = max(y[0], 0.0) ** p["h"]
            r = p["vmax"] * ch / (km_h + ch)
            return [-r, r]
        return f, None

    def twin_params(self, p):
        return p

    def invariants(self, p):
        return [("mass", [1.0, 1.0], 0.0)]


class Power(Fixture):
    """Power-law elimination `k A^gamma` at `gamma = 1`: linear elimination as a model with an
    estimated clearance exponent writes it, so that `pow` refuses an amount at or below zero. Its
    quiet tail falls below the absolute tolerance by 72 h."""

    def __init__(self):
        super().__init__("power_gamma_1", ["Central", "Eliminated"], 100.0,
                         [0.5, 1.0, 2.0, 4.0, 8.0, 12.0], 72.0, 12.0, 0.5)
        self.k = {"K": 0.5, "GAMMA": 1.0}

    def model(self):
        rate = mul(ind("K_i"), pw(st("Central"), fx("GAMMA")))
        return package(self.name, [parameter(k, v) for k, v in self.k.items()] + [parameter("SIGMA", 0.5, "residual", "nonnegative")],
                       ["ETA_K"],
                       [{"id": "K_i", "unit": {"symbol": "1"}, "expression": mul(fx("K"), exp_eta("ETA_K"))}],
                       self.states, [neg(rate), rate], "Central", ADDITIVE)

    def individual(self, eta):
        return {"k": self.k["K"] * math.exp(eta[0]), "gamma": self.k["GAMMA"]}

    def rhs(self, p):
        def f(_t, y):
            r = p["k"] * max(y[0], 0.0) ** p["gamma"]
            return [-r, r]
        return f, None

    def twin_params(self, p):
        return p

    def invariants(self, p):
        return [("mass", [1.0, 1.0], 0.0)]


class Tmdd(Fixture):
    """Target-mediated disposition with accumulators: issue #251's TMDD with kel, kdeg, kint routed
    into `L_eliminated`, `R_degraded` and `RL_internalized`."""

    BASE = {"KEL": 0.1, "KOFF": 0.2, "KSYN": 2.0, "KDEG": 0.2, "KINT": 0.1}

    def __init__(self, kon):
        super().__init__(f"tmdd_kon_{kon:g}", ["L", "R", "RL", "L_eliminated", "R_degraded", "RL_internalized"], 20.0,
                         [0.05, 0.25, 1.0, 3.0, 6.0, 12.0], 72.0, 24.0, 0.1 + kon * 10.0)
        self.k = dict(self.BASE, KON=kon)

    def model(self):
        l, r, rl = st("L"), st("R"), st("RL")
        binding = mul(ind("KON_i"), l, r)
        individual = [
            {"id": "KEL_i", "unit": {"symbol": "1"}, "expression": mul(fx("KEL"), exp_eta("ETA_KEL"))},
            {"id": "R0_i", "unit": {"symbol": "1"}, "expression": div(fx("KSYN"), fx("KDEG"))},
        ] + [{"id": f"{k}_i", "unit": {"symbol": "1"}, "expression": fx(k)} for k in ("KON", "KOFF", "KSYN", "KDEG", "KINT")]
        derivatives = [
            add(neg(mul(ind("KEL_i"), l)), neg(binding), mul(ind("KOFF_i"), rl)),
            add(ind("KSYN_i"), neg(mul(ind("KDEG_i"), r)), neg(binding), mul(ind("KOFF_i"), rl)),
            add(binding, neg(mul(add(ind("KOFF_i"), ind("KINT_i")), rl))),
            mul(ind("KEL_i"), l),
            mul(ind("KDEG_i"), r),
            mul(ind("KINT_i"), rl),
        ]
        return package(self.name, [parameter(k, v) for k, v in self.k.items()] + [parameter("PROP_ERR", 0.1, "residual", "nonnegative")],
                       ["ETA_KEL"], individual, self.states, derivatives, "L",
                       {"kind": "proportional_normal", "sigma_prop": "PROP_ERR"},
                       initial={"R": {"source": "individual", "id": "R0_i"}})

    def individual(self, eta):
        k = self.k
        return {"kel": k["KEL"] * math.exp(eta[0]), "kon": k["KON"], "koff": k["KOFF"], "kint": k["KINT"],
                "ksyn": k["KSYN"], "kdeg": k["KDEG"]}

    def initial(self, p):
        return [0.0, p["ksyn"] / p["kdeg"], 0.0, 0.0, 0.0, 0.0]

    def rhs(self, p):
        def f(_t, y):
            l, r, rl = y[0], y[1], y[2]
            b = p["kon"] * l * r
            return [-p["kel"] * l - b + p["koff"] * rl, p["ksyn"] - p["kdeg"] * r - b + p["koff"] * rl,
                    b - (p["koff"] + p["kint"]) * rl, p["kel"] * l, p["kdeg"] * r, p["kint"] * rl]
        return f, None

    def twin_params(self, p):
        return p

    def invariants(self, p):
        # Ligand: L + RL + L_eliminated + RL_internalized equals the dose. Target:
        # R + RL + R_degraded + RL_internalized - ksyn t equals R0.
        return [("ligand", [1.0, 0.0, 1.0, 1.0, 0.0, 1.0], 0.0),
                ("target", [0.0, 1.0, 1.0, 0.0, 1.0, 1.0], p["ksyn"])]


def fixtures():
    out = [Linear2("linear2", 0.2, 0.5, 0.25, 72.0),
           Linear2("linear2_stiff", 0.05, 1000.0, 1000.0, 400.0)]
    out += [MichaelisMenten(r) for r in (1.0, 10.0, 100.0, 1000.0)]
    out.append(Hill())
    out.append(Power())
    out += [Tmdd(kon) for kon in (0.03, 1.0, 10.0, 100.0)]
    return out


# ------------------------------------------------------------------------------------------- scenarios
def scenario(fixture, variant):
    """`(doses, outputs, eta)`: doses `[(time, amount, duration or None)]` into the first compartment."""
    dose = fixture.scale
    eta = [0.0]
    times = list(fixture.base_times)
    doses = [(0.0, dose, None)]
    if variant == "dense":
        times = list(np.round(np.linspace(fixture.base_times[0], fixture.base_times[-1], 50), 6))
    elif variant == "multidose":
        tau = fixture.dose_interval
        doses = [(k * tau, dose * 0.3, None) for k in range(30)]
        # Two reads per interval, never at a dose time.
        times = sorted({round(k * tau + f * tau, 6) for k in range(30) for f in (0.1, 0.95)})
    elif variant == "tail":
        times = sorted(set(times) | {round(t, 6) for t in np.geomspace(fixture.base_times[-1], fixture.tail_time, 8)})
    elif variant == "infusion":
        doses = [(0.0, dose, fixture.base_times[2])]
    elif variant.startswith("eta"):
        eta = [float(variant[3:]) * OMEGA_SD]
    elif variant != "base":
        raise ValueError(variant)
    return doses, times, eta


VARIANTS = ["dense", "multidose", "tail", "infusion", "eta+3", "eta-3", "eta+5", "eta-5"]


def events_document(doses, times, values=None):
    records = []
    for i, (t, amount, duration) in enumerate(doses):
        record = {"subject": "1", "time": t, "order": 0, "source_row": len(records), "kind": "dose",
                  "administration": "iv", "amount": amount}
        if duration is not None:
            record["rate"] = amount / duration
            record["duration"] = duration
        records.append(record)
    for i, t in enumerate(times):
        records.append({"subject": "1", "time": t, "order": None, "source_row": len(records), "kind": "observation",
                        "value": 1.0 if values is None else values[i]})
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


# ----------------------------------------------------------------------------------------------- oracle
def oracle(fixture, p, doses, times, initial=None):
    """Every amount at `times` (rows), by Radau at rtol 1e-12 between the declared dose events."""
    f, _ = fixture.rhs(p)
    y = np.array(fixture.initial(p) if initial is None else initial, dtype=float)
    stops = sorted({t for t, _, _ in doses} | {t + d for t, _, d in doses if d} | set(times))
    out = {}
    t = 0.0
    for stop in stops:
        rate = np.zeros(len(y))
        for (td, amount, duration) in doses:
            if duration and td <= t < td + duration:
                rate[0] += amount / duration
        if stop > t:
            sol = solve_ivp(lambda s, z: np.asarray(f(s, z)) + rate, (t, stop), y, method="Radau",
                            rtol=1e-12, atol=1e-14 * fixture.scale)
            if not sol.success:
                raise RuntimeError(f"oracle failed on {fixture.name}: {sol.message}")
            y = sol.y[:, -1]
            t = stop
        for (td, amount, duration) in doses:
            if td == t and not duration:
                y[0] += amount
        if t in times:
            out[t] = y.copy()
    return np.array([out[t] for t in times])


def lambert_w_of_exp(x):
    """`W(exp(x))`, in log space where `exp(x)` overflows: Newton on `w + ln w = x`."""
    if x < 500.0:
        return float(np.real(lambertw(np.exp(x))))
    w = x - math.log(x)
    for _ in range(50):
        step = (w + math.log(w) - x) / (1.0 + 1.0 / w)
        w -= step
        if abs(step) < 1e-15 * w:
            break
    return w


def oracle_self_checks(fixture_list):
    """The oracle against closed forms: matrix exponential (linear), Lambert W (Michaelis-Menten)."""
    checks = []
    for fixture in fixture_list:
        if isinstance(fixture, Linear2):
            p = fixture.individual([0.0])
            _, a = fixture.rhs(p)
            times = fixture.base_times
            numeric = oracle(fixture, p, [(0.0, fixture.scale, None)], times)
            exact = np.array([expm(a * t) @ np.array([fixture.scale, 0.0, 0.0]) for t in times])
        elif isinstance(fixture, MichaelisMenten):
            p = fixture.individual([0.0])
            times = fixture.base_times
            numeric = oracle(fixture, p, [(0.0, fixture.scale, None)], times)
            a0, km, vmax = fixture.scale, p["km"], p["vmax"]
            log_z = np.log(a0 / km) + (a0 - vmax * np.array(times)) / km
            central = km * np.array([lambert_w_of_exp(x) for x in log_z])
            exact = np.column_stack([central, a0 - central])
        elif isinstance(fixture, Power):
            p = fixture.individual([0.0])
            times = list(fixture.base_times) + [24.0, 48.0, 72.0]
            numeric = oracle(fixture, p, [(0.0, fixture.scale, None)], times)
            central = fixture.scale * np.exp(-p["k"] * np.array(times))
            exact = np.column_stack([central, fixture.scale - central])
        else:
            continue
        error = float(np.max(np.abs(numeric - exact)) / fixture.scale)
        checks.append({"fixture": fixture.name, "max_error_over_scale": error})
        assert error < 1e-9, (fixture.name, error)
    return checks


# ---------------------------------------------------------------------------------------------- running
def call(root, request):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(request, handle)
        path = handle.name
    try:
        done = subprocess.run([str(root / BINARY), path], capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return {"timeout": True}
    finally:
        os.unlink(path)
    if done.returncode != 0:
        return {"crash": done.stderr[-2000:]}
    return json.loads(done.stdout)


def write_inputs(directory, fixture, doses, times, values=None):
    model = directory / f"{fixture.name}.model.json"
    if not model.exists():
        model.write_bytes(json.dumps(fixture.model()).encode())
    events = directory / f"{fixture.name}_{abs(hash((tuple(doses), tuple(times), tuple(values or ())))) % 10**12}.events.json"
    events.write_bytes(json.dumps(events_document(doses, times, values)).encode())
    return str(model), str(events)


def atol_for(fixture, rtol):
    return ATOL_PER_RTOL_AND_SCALE * rtol * fixture.scale


def solve_runs(fixture, eta, methods, orders, rtols):
    runs = []
    for method in methods:
        for order in orders:
            if method == "rodas4_jet" and order == "value_only":
                continue  # no value-only path, a permanent scope boundary (rodas4_jet.rs)
            for rtol in rtols:
                runs.append({"method": method, "order": order, "rtol": rtol, "atol": atol_for(fixture, rtol), "eta": eta})
    return runs


def invariant_residual(fixture, p, doses, outputs):
    """Max over outputs and declared invariants of |c . y(t) - expected(t)| / scale."""
    worst = 0.0
    y0 = np.array(fixture.initial(p))
    for _, coefficients, synthesis in fixture.invariants(p):
        c = np.array(coefficients)
        for entry in outputs:
            t, y = entry["time"], entry["amounts"]
            if any(v is None for v in y):
                return None
            dosed = sum(min(amount, amount * max(0.0, t - td) / d) if d else (amount if td <= t else 0.0)
                        for td, amount, d in doses) * c[0]
            expected = float(c @ y0) + dosed + synthesis * t
            worst = max(worst, abs(float(c @ np.array(y)) - expected) / fixture.scale)
    return worst


def score_solve(fixture, p, doses, times, truth, result):
    run = result["run"]
    atol = run["atol"]
    scored = {key: result.get(key) for key in (
        "ok", "wall_ms", "accepted_steps", "rejected_trials", "tape_evaluations", "domain_errors",
        "domain_errors_at_negative", "accepted_min", "output_min", "evaluated_min", "rejected_min", "auto_explicit_fallbacks")}
    scored.update({k: run[k] for k in ("method", "order", "rtol", "atol")})
    scored["eta"] = run["eta"]
    if "error" in result:
        scored["error"] = result["error"]
    telemetry = result.get("telemetry") or {}
    attempts = telemetry.get("steps", 0) + telemetry.get("error_test_failures", 0)
    scored["attempts"] = attempts
    scored["work"] = {k: telemetry.get(k) for k in ("steps", "error_test_failures", "newton_iterations", "linear_solver_setups",
                                                     "rhs_evaluations", "jacobian_evaluations", "jacobian_products", "back_solves",
                                                     "failed_solves")}
    negative = result["domain_errors_at_negative"]
    scored["domain_share"] = (negative / attempts) if attempts else (1.0 if negative else 0.0)
    scored["boundary_domain_errors"] = result["domain_errors"] - negative
    floor = NEGATIVE_ATOLS * atol
    lows = [v for key in ("accepted_min", "output_min") for v in (result.get(key) or []) if v is not None]
    scored["min_amount"] = min(lows) if lows else None
    scored["negative"] = bool(lows) and min(lows) < -floor
    scored["min_evaluated"] = min([v for v in (result.get("evaluated_min") or []) if v is not None], default=None)
    if result["ok"] and any(v is None for v in result["predictions"]):
        scored["ok"], scored["error"] = False, {"kind": "non_finite_prediction"}
    if scored["ok"]:
        predictions = np.array(result["predictions"], dtype=float)
        observed = truth[:, 0]
        scale = np.maximum(np.abs(observed), 1e-6 * fixture.scale)
        scored["prediction_error"] = float(np.max(np.abs(predictions - observed) / scale))
        scored["invariant_residual"] = invariant_residual(fixture, p, doses, result["outputs"])
    return scored


def phase0_solve(root, workdir, fixture_list, workers):
    """The factorial on each fixture's base scenario, then each variant one at a time."""
    jobs = []
    for fixture in fixture_list:
        for variant in ["base"] + VARIANTS:
            doses, times, eta = scenario(fixture, variant)
            if variant == "base":
                runs = solve_runs(fixture, eta, METHODS, ORDERS, RTOLS)
            else:
                runs = solve_runs(fixture, eta, METHODS, VARIANT_ORDERS, VARIANT_RTOLS)
            model, events = write_inputs(workdir, fixture, doses, times)
            # One request per stepper and order keeps each process short, and a stepper that runs
            # past the timeout at one order (rodas4's widened higher order on TMDD) loses that
            # order only.
            for method, order in [(m, o) for m in METHODS for o in ORDERS]:
                subset = [r for r in runs if r["method"] == method and r["order"] == order]
                if subset:
                    jobs.append((fixture, variant, doses, times, eta, {
                        "mode": "solve", "model": model, "events": events, "compartments": len(fixture.states),
                        "repeats": 3, "runs": subset}))

    def work(job):
        fixture, variant, doses, times, eta, request = job
        p = fixture.individual(eta)
        truth = oracle(fixture, p, doses, times)
        response = call(root, request)
        if "results" not in response:
            return [{"fixture": fixture.name, "variant": variant, "method": request["runs"][0]["method"],
                     "harness_failure": response}]
        return [dict(score_solve(fixture, p, doses, times, truth, r), fixture=fixture.name, variant=variant)
                for r in response["results"]]

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, batch in enumerate(pool.map(work, jobs), 1):
            rows.extend(batch)
            if done % 25 == 0:
                print(f"phase 0 solve: {done}/{len(jobs)} requests", file=sys.stderr)
    return rows


def simulated_population(fixture, subjects, seed):
    """`subjects` subjects from the oracle at eta draws, with 10% proportional noise (fixed seed)."""
    rng = np.random.default_rng(seed)
    doses, times, _ = scenario(fixture, "base")
    out = []
    for _ in range(subjects):
        eta = [float(rng.normal(0.0, OMEGA_SD))]
        truth = oracle(fixture, fixture.individual(eta), doses, times)[:, 0]
        out.append([max(v * (1.0 + 0.1 * rng.normal()), 1e-6 * fixture.scale) for v in truth])
    return doses, times, out


def population_events(doses, times, values):
    records = []
    for s, subject_values in enumerate(values):
        document = events_document(doses, times, subject_values)
        for record in document["records"]:
            records.append(dict(record, subject=str(s + 1), source_row=len(records)))
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


def phase0_objective(root, workdir, fixture_list, workers):
    """The population objective by stepper and tolerance, from the zero start and from |eta| = 4 SD."""
    jobs = []
    for fixture in fixture_list:
        doses, times, values = simulated_population(fixture, 12, seed=14)
        model = workdir / f"{fixture.name}.model.json"
        if not model.exists():
            model.write_bytes(json.dumps(fixture.model()).encode())
        events = workdir / f"{fixture.name}_population.events.json"
        events.write_bytes(json.dumps(population_events(doses, times, values)).encode())
        runs = [{"method": "bdf", "rtol": 1e-12, "atol": atol_for(fixture, 1e-12), "reference": True}]
        for method in METHODS:
            for rtol in (1e-4, 1e-5, 1e-6, 1e-8):
                runs.append({"method": method, "rtol": rtol, "atol": atol_for(fixture, rtol)})
                for start in (4.0, -4.0):
                    runs.append({"method": method, "rtol": rtol, "atol": atol_for(fixture, rtol),
                                 "eta_start": [start * OMEGA_SD]})
        for method in ["bdf"] + METHODS[1:]:
            subset = [r for r in runs if r["method"] == method]
            jobs.append((fixture, {"mode": "objective", "model": str(model), "events": str(events),
                                   "compartments": len(fixture.states), "repeats": 1, "runs": subset}))

    def work(job):
        fixture, request = job
        response = call(root, request)
        if "results" not in response:
            return [{"fixture": fixture.name, "harness_failure": response}]
        out = []
        for r in response["results"]:
            row = {"fixture": fixture.name, **{k: r["run"].get(k) for k in ("method", "rtol", "eta_start", "reference")}}
            row.update({k: r.get(k) for k in ("ok", "objective", "failed_subjects", "unconverged_subjects", "failures",
                                              "wall_ms", "solver_failures", "error", "tape_evaluations", "domain_errors",
                                              "domain_errors_at_negative", "evaluated_min", "accepted_min")})
            out.append(row)
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(work, jobs):
            rows.extend(batch)
    references = {r["fixture"]: r["objective"] for r in rows if r.get("reference")}
    for r in rows:
        reference = references.get(r["fixture"])
        if r.get("objective") is not None and reference is not None:
            r["objective_gap"] = r["objective"] - reference
    return rows


def phase0_cost(root, workdir, fixture_list):
    """Wall time of each stepper's base scenario at each tolerance, one request at a time."""
    rows = []
    for fixture in fixture_list:
        doses, times, eta = scenario(fixture, "base")
        model, events = write_inputs(workdir, fixture, doses, times)
        for method in METHODS:
            runs = [r for r in solve_runs(fixture, eta, [method], ["value_only", "first_order", "second_order"], RTOLS)]
            response = call(root, {"mode": "solve", "model": model, "events": events,
                                   "compartments": len(fixture.states), "repeats": 7, "runs": runs})
            for r in response.get("results", []):
                rows.append({"fixture": fixture.name, "method": method, "order": r["run"]["order"],
                             "rtol": r["run"]["rtol"], "ok": r["ok"], "wall_ms": r["wall_ms"]})
    return rows


# -------------------------------------------------------------------------------------------- phase 1
def positive_start(fixture, p):
    """The fixture's initial state with every empty compartment given 5% of the scale: the order
    study's control for a Patankar weight read off an empty receiver."""
    return [v if v > 0 else 0.05 * fixture.scale for v in fixture.initial(p)]


def prototype_request(fixture, doses, times, eta, runs, initial=None):
    p = fixture.individual(eta)
    return {"mode": "prototype", "fixture": fixture_kind(fixture), "params": fixture.twin_params(p),
            "initial": fixture.initial(p) if initial is None else initial,
            "doses": [dict({"time": t, "amount": a, "compartment": 0}, **({"duration": d} if d else {}))
                      for t, a, d in doses],
            "outputs": times, "runs": runs, "repeats": 3}


def fixture_kind(fixture):
    return {Linear2: "linear2", MichaelisMenten: "mm", Hill: "hill", Power: "power", Tmdd: "tmdd"}[type(fixture)]


def lifted_invariants(fixture, p, doses, outputs):
    """For TMDD's lifted twin: ligand and target totals on their own pairwise halves (exact for
    a conservative scheme), max over outputs, over scale."""
    if not isinstance(fixture, Tmdd):
        return None
    worst = 0.0
    r0 = p["ksyn"] / p["kdeg"]
    for entry in outputs:
        t, y = entry["time"], entry["twin"]
        dosed = sum(min(amount, amount * max(0.0, t - td) / d) if d else (amount if td <= t else 0.0) for td, amount, d in doses)
        ligand = y[0] + y[2] + y[4] + y[6] - dosed
        target = y[1] + y[3] + y[5] + y[7] - p["ksyn"] * t - r0
        worst = max(worst, abs(ligand) / fixture.scale, abs(target) / fixture.scale)
    return worst


def phase1(root, fixture_list, workers):
    jobs = []
    for fixture in fixture_list:
        for variant in ["base", "dense", "multidose", "tail", "infusion", "eta+3", "eta-3"]:
            doses, times, eta = scenario(fixture, variant)
            runs = []
            for scheme in SCHEMES:
                for rtol in PROTOTYPE_RTOLS:
                    run = {"scheme": scheme, "rtol": rtol, "atol": atol_for(fixture, rtol)}
                    if scheme == "nsfd":
                        run["lambda"] = fixture.lam
                    runs.append(run)
            jobs.append((fixture, variant, doses, times, eta, prototype_request(fixture, doses, times, eta, runs)))
        # The order study: fixed steps on the base scenario, halving.
        doses, times, eta = scenario(fixture, "base")
        h0 = fixture.base_times[0] / 2.0
        runs = [{"scheme": scheme, "fixed_dt": h0 / 2 ** k} for scheme in SCHEMES for k in range(8)]
        for run in runs:
            if run["scheme"] == "nsfd":
                run["lambda"] = fixture.lam
        jobs.append((fixture, "order", doses, times, eta, prototype_request(fixture, doses, times, eta, runs)))
        start = positive_start(fixture, fixture.individual(eta))
        jobs.append((fixture, "order_positive_start", doses, times, eta,
                     prototype_request(fixture, doses, times, eta, runs, initial=start)))

    def work(job):
        fixture, variant, doses, times, eta, request = job
        p = fixture.individual(eta)
        truth = oracle(fixture, p, doses, times, initial=request["initial"])
        response = call(root, request)
        if "results" not in response:
            return [{"fixture": fixture.name, "variant": variant, "harness_failure": response}]
        out = []
        for r in response["results"]:
            row = {"fixture": fixture.name, "variant": variant, **r["run"]}
            row.update({k: r.get(k) for k in ("ok", "wall_ms", "accepted_steps", "rejected_steps", "flow_evaluations",
                                              "linear_solves", "folded_terms", "min_any_stage", "accepted_min",
                                              "max_lift_gap", "error")})
            if r["ok"] and any(v is None for o in r["outputs"] for v in o["amounts"]):
                row["ok"], row["error"] = False, "non-finite output"
            if row["ok"]:
                amounts = np.array([o["amounts"] for o in r["outputs"]])
                observed = truth[:, 0]
                scale = np.maximum(np.abs(observed), 1e-6 * fixture.scale)
                row["prediction_error"] = float(np.max(np.abs(amounts[:, 0] - observed) / scale))
                row["state_error_over_scale"] = float(np.max(np.abs(amounts - truth)) / fixture.scale)
                row["invariant_residual"] = invariant_residual(fixture, p, doses, r["outputs"])
                row["lifted_invariant_residual"] = lifted_invariants(fixture, p, doses, r["outputs"])
            out.append(row)
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(work, jobs):
            rows.extend(batch)
    return rows


def twin_checks(root, workdir, fixture_list):
    out = []
    for fixture in fixture_list:
        model = workdir / f"{fixture.name}.model.json"
        if not model.exists():
            model.write_bytes(json.dumps(fixture.model()).encode())
        p = fixture.individual([0.0])
        scales = [fixture.scale] * len(fixture.states)
        if isinstance(fixture, Tmdd):
            scales = [fixture.scale, 2 * p["ksyn"] / p["kdeg"], fixture.scale, fixture.scale, 100.0, fixture.scale]
        response = call(root, {"mode": "twin", "model": str(model), "fixture": fixture_kind(fixture),
                               "params": fixture.twin_params(p), "scales": scales, "samples": 500})
        out.append({"fixture": fixture.name, **response})
    return out


# ------------------------------------------------------------------------------------------------- gate
def gate(solve_rows, objective_rows, cost_rows):
    valid = lambda row: all(abs(e) <= 4.0 * OMEGA_SD + 1e-12 for e in (row.get("eta") or [0.0]))
    a = [r for r in solve_rows if "harness_failure" not in r and r["rtol"] <= 1e-6 and r.get("negative")]
    b_failures = [r for r in solve_rows if "harness_failure" not in r and valid(r) and not r["ok"]
                  and r.get("domain_errors_at_negative", 0) > 0]
    boundary = [r for r in solve_rows if "harness_failure" not in r and not r["ok"]
                and r.get("domain_errors_at_negative", 0) == 0 and r.get("boundary_domain_errors", 0) > 0]
    b_share = [r for r in solve_rows if "harness_failure" not in r and (r.get("domain_share") or 0.0) >= DOMAIN_SHARE]
    b_subjects = [r for r in objective_rows if (r.get("failed_subjects") or 0) > 0 and "harness_failure" not in r
                  and (r.get("domain_errors_at_negative") or 0) > 0]
    other_subjects = [r for r in objective_rows if (r.get("failed_subjects") or 0) > 0 and "harness_failure" not in r
                      and not (r.get("domain_errors_at_negative") or 0) > 0]
    # (c): a loose-tolerance run good enough and cheap enough to want, that the admissible set refuses.
    cost = {(r["fixture"], r["method"], r["order"], r["rtol"]): r["wall_ms"] for r in cost_rows if r["ok"]}
    gaps = {(r["fixture"], r["method"], r["rtol"]): r.get("objective_gap") for r in objective_rows
            if r.get("eta_start") is None and not r.get("reference")}
    c = []
    for r in solve_rows:
        if "harness_failure" in r or r["variant"] != "base" or r["rtol"] not in LOOSE_RTOLS or not r["ok"]:
            continue
        if (r.get("prediction_error") or 1.0) > ACCEPTABLE_RELATIVE_ERROR:
            continue
        gap = gaps.get((r["fixture"], r["method"], r["rtol"]))
        if gap is None or abs(gap) > ACCEPTABLE_OBJECTIVE_GAP:
            continue
        loose, default = cost.get((r["fixture"], r["method"], r["order"], r["rtol"])), cost.get((r["fixture"], r["method"], r["order"], DEFAULT_RTOL))
        if loose is None or default is None or default / loose < CHEAPER:
            continue
        if r.get("negative") or (r.get("domain_share") or 0.0) >= DOMAIN_SHARE or (not r["ok"] and r.get("domain_errors_at_negative", 0) > 0):
            c.append(r)
    key = lambda r: {k: r.get(k) for k in ("fixture", "variant", "method", "order", "rtol", "eta", "min_amount",
                                           "domain_share", "domain_errors", "domain_errors_at_negative", "error",
                                           "failed_subjects", "failures", "eta_start")}
    return {
        "a_negative_amounts": [key(r) for r in a],
        "b_domain_failures": [key(r) for r in b_failures],
        "b_domain_share": [key(r) for r in b_share],
        "b_subject_failures": [key(r) for r in b_subjects],
        "c_loose_tolerance_refused": [key(r) for r in c],
        "boundary_domain_failures": [key(r) for r in boundary],
        "subject_failures_without_domain_errors": [key(r) for r in other_subjects],
        "tripped": {"a": bool(a), "b": bool(b_failures or b_share or b_subjects), "c": bool(c)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--fixtures")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--skip-objective", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--phases", default="twin,solve,cost,objective,prototype",
                        help="for development: the phases to run (the evidence runs them all)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    fixture_list = fixtures()
    if args.fixtures:
        wanted = set(args.fixtures.split(","))
        fixture_list = [f for f in fixture_list if f.name in wanted]
    report = {
        "schema": "mantra.validation.generic-ode-admissibility/v1alpha1",
        "declarations": {
            "methods": METHODS, "orders": ORDERS, "rtols": RTOLS, "variant_rtols": VARIANT_RTOLS,
            "variant_orders": VARIANT_ORDERS, "variants": VARIANTS, "atol": f"{ATOL_PER_RTOL_AND_SCALE} * rtol * scale",
            "gate": {"negative_atols": NEGATIVE_ATOLS, "domain_share": DOMAIN_SHARE,
                     "acceptable_relative_error": ACCEPTABLE_RELATIVE_ERROR,
                     "acceptable_objective_gap": ACCEPTABLE_OBJECTIVE_GAP, "cheaper": CHEAPER,
                     "loose_rtols": list(LOOSE_RTOLS), "default_rtol": DEFAULT_RTOL, "valid_eta_sd": 4.0},
            "schemes": SCHEMES, "prototype_rtols": PROTOTYPE_RTOLS,
            "fixtures": [{"name": f.name, "states": f.states, "scale": f.scale, "parameters": f.k,
                          "invariants": [name for name, _, _ in f.invariants(f.individual([0.0]))],
                          "nsfd_lambda": f.lam} for f in fixture_list],
        },
        "oracle_self_checks": oracle_self_checks(fixture_list),
        "workers": args.workers,
    }
    with tempfile.TemporaryDirectory() as directory:
        workdir = Path(directory)
        phases = set(args.phases.split(","))
        report["phases"] = sorted(phases)
        report["twin_checks"] = twin_checks(root, workdir, fixture_list) if "twin" in phases else []
        print("phase 0: solves", file=sys.stderr)
        report["solve"] = phase0_solve(root, workdir, fixture_list, args.workers) if "solve" in phases else []
        print("phase 0: cost (one request at a time)", file=sys.stderr)
        report["cost"] = phase0_cost(root, workdir, fixture_list) if "cost" in phases else []
        print("phase 0: population objective", file=sys.stderr)
        report["objective"] = ([] if args.skip_objective or "objective" not in phases
                               else phase0_objective(root, workdir, fixture_list, args.workers))
        print("phase 1: prototypes", file=sys.stderr)
        report["prototype"] = phase1(root, fixture_list, args.workers) if "prototype" in phases else []
    report["gate"] = gate(report["solve"], report["objective"], report["cost"])
    evidence_provenance.stamp(report, root)
    output = Path(args.output) if args.output else root / LAYER / "reports" / "generic_ode_admissibility.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(json.dumps(report["gate"]["tripped"]))


if __name__ == "__main__":
    main()
