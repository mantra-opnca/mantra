"""The cells of the programmed-network study (issue #447, `validation/iwsp/`): each track's parent
model, its known, null and misspecified truths, the subjects each truth draws, and the arms that are
fixed before any agent runs. The data come from NumPy and SciPy here, never from MANTRA."""

import copy
import json
import math
import threading

import numpy as np
from scipy.integrate import solve_ivp

NETWORK = "N"
# SciPy's LSODA keeps its state in one place, so one thread at a time draws a cohort.
LSODA = threading.Lock()
EVENTS = "mantra.events/v1alpha5"


# ---- expressions ------------------------------------------------------------------------------
def fx(i): return {"op": "fixed", "id": i}
def ind(i): return {"op": "individual", "id": i}
def st(i): return {"op": "state", "id": i}
def cov(i): return {"op": "covariate", "id": i}
def eta(i): return {"op": "random_effect", "id": i}
def mul(*a): return {"op": "multiply", "args": list(a)}
def add(*a): return {"op": "add", "args": list(a)}
def sub(a, b): return {"op": "subtract", "left": a, "right": b}
def div(a, b): return {"op": "divide", "numerator": a, "denominator": b}
def neg(a): return {"op": "negate", "arg": a}
def exp(a): return {"op": "exp", "arg": a}
def lognormal(parameter, effect): return mul(fx(parameter), exp(eta(effect)))
def net(output, *inputs):
    return {"op": "network", "network": NETWORK, "output": output, "inputs": list(inputs)}


def parameter(i, value, unit, domain="positive", role="structural"):
    return {"id": i, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def sd(i, value, unit="1"):
    return parameter(i, value, unit, "nonnegative", "residual")


def individual(i, expression, unit):
    return {"id": i, "expression": expression, "unit": {"symbol": unit}}


def output(i, expression, unit):
    return {"id": i, "expression": expression, "unit": {"symbol": unit}}


def endpoint(i, port, likelihood, unit):
    return {"id": i, "component": "M", "prediction": {"output": {"id": port}},
            "likelihood": likelihood, "unit": {"symbol": unit}}


def package(i, parameters, effects, sds, individuals, component, endpoints, outputs=None):
    n = len(effects)
    model = {
        "id": i,
        "parameters": parameters,
        "random_effects": [{"id": "IIV", "effects": effects, "covariance": [
            [sds[r] ** 2 if r == c else 0.0 for c in range(n)] for r in range(n)]}],
        "individual_parameters": individuals,
        "components": [component],
        "endpoints": endpoints,
    }
    if outputs:
        model["interface"] = {"outputs": outputs}
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model,
            "data_bindings": [], "capability_requirements": [], "extensions": {}}


# ---- parents ----------------------------------------------------------------------------------
def parent_a():
    """Two responses, each proportional to a steady-state concentration that is itself an
    individual parameter: nothing mechanistic is left under the network that replaces them. The
    state is idle, there because a package has one structural component."""
    return package(
        "programmed-response",
        [parameter("CL", 5.0, "L/h"), parameter("E1", 30.0, "%"), parameter("E2", 30.0, "%"),
         parameter("C0", 10.0, "mg/L"), parameter("K0", 1.0, "1/h"),
         sd("SD_C", 0.15), sd("SD_1", 4.0, "%"), sd("SD_2", 4.0, "%")],
        ["ETA_CL", "ETA_E"], [0.3, 0.3],
        [individual("CL_i", lognormal("CL", "ETA_CL"), "L/h"),
         individual("CSS_i", div(cov("RATE"), ind("CL_i")), "mg/L"),
         individual("E1_i", lognormal("E1", "ETA_E"), "%"),
         individual("E2_i", lognormal("E2", "ETA_E"), "%")],
        {"id": "M", "kind": "generic_ode", "compartments": ["Idle"],
         "derivatives": [neg(mul(fx("K0"), st("Idle")))],
         "dosing": {"mode": "direct", "dose_compartment": "Idle"}},
        [endpoint("CONC", "CP", {"kind": "proportional_normal", "sigma_prop": "SD_C"}, "mg/L"),
         endpoint("R1", "RESP1", {"kind": "additive_normal", "sigma_add": "SD_1"}, "%"),
         endpoint("R2", "RESP2", {"kind": "additive_normal", "sigma_add": "SD_2"}, "%")],
        [output("CP", ind("CSS_i"), "mg/L"),
         output("RESP1", mul(ind("E1_i"), div(ind("CSS_i"), fx("C0"))), "%"),
         output("RESP2", mul(ind("E2_i"), div(ind("CSS_i"), fx("C0"))), "%")])


def exchange(q1, q2):
    """The two derivatives of a closed exchange, each flux in both of them."""
    return [add(neg(mul(ind("V1_i"), q1)), mul(ind("V2_i"), q2)),
            sub(mul(ind("V1_i"), q1), mul(ind("V2_i"), q2))]


def parent_b():
    """A closed exchange between two states with linear fluxes."""
    return package(
        "programmed-exchange",
        [parameter("V1", 15.0, "mg/h"), parameter("V2", 10.0, "mg/h"),
         parameter("A0", 50.0, "mg"),
         sd("ADD_A", 1.0, "mg"), sd("PROP_A", 0.15), sd("ADD_B", 1.0, "mg"), sd("PROP_B", 0.15)],
        ["ETA_V1", "ETA_V2"], [0.3, 0.3],
        [individual("V1_i", lognormal("V1", "ETA_V1"), "mg/h"),
         individual("V2_i", lognormal("V2", "ETA_V2"), "mg/h")],
        {"id": "M", "kind": "generic_ode", "compartments": ["A", "B"],
         "derivatives": exchange(div(st("A"), fx("A0")), div(st("B"), fx("A0"))),
         "dosing": {"mode": "direct", "dose_compartment": "A"}},
        [endpoint("Y_A", "AMOUNT_A", {"kind": "combined_normal", "sigma_add": "ADD_A",
                                      "sigma_prop": "PROP_A"}, "mg"),
         endpoint("Y_B", "AMOUNT_B", {"kind": "combined_normal", "sigma_add": "ADD_B",
                                      "sigma_prop": "PROP_B"}, "mg")],
        [output("AMOUNT_A", st("A"), "mg"), output("AMOUNT_B", st("B"), "mg")])


def central(renal_flux):
    """The central balance: absorption, a linear loss, and the renal flux under study."""
    return sub(sub(mul(fx("KA"), st("Depot")),
                   mul(div(fx("CLNR"), fx("V")), st("Central"))), renal_flux)


def parent_h():
    """One compartment by two routes, with a renal flux that is linear and ignores renal function."""
    return package(
        "programmed-renal-flux",
        [parameter("KA", 1.0, "1/h"), parameter("CLNR", 1.0, "L/h"), parameter("V", 20.0, "L"),
         parameter("VR", 10.0, "mg/h"), parameter("A0", 60.0, "mg"),
         sd("ADD", 0.05, "mg/L"), sd("PROP", 0.15)],
        ["ETA_VR"], [0.3],
        [individual("VR_i", lognormal("VR", "ETA_VR"), "mg/h")],
        {"id": "M", "kind": "generic_ode", "compartments": ["Depot", "Central"],
         "derivatives": [neg(mul(fx("KA"), st("Depot"))),
                         central(mul(ind("VR_i"), div(st("Central"), fx("A0"))))],
         "dosing": {"mode": "routes", "iv": {"compartment": "Central"},
                    "extravascular": {"kind": "direct", "compartment": "Depot"}}},
        [endpoint("DV", "CP", {"kind": "combined_normal", "sigma_add": "ADD",
                               "sigma_prop": "PROP"}, "mg/L")],
        [output("CP", div(st("Central"), fx("V")), "mg/L")])


def parent_c():
    """One-compartment oral kinetics whose clearance ignores body weight."""
    model = package(
        "programmed-covariate",
        [parameter("CL", 5.0, "L/h"), parameter("V", 30.0, "L"), parameter("KA", 1.0, "1/h"),
         sd("ADD", 0.02, "mg/L"), sd("PROP", 0.15)],
        ["ETA_CL", "ETA_V"], [0.3, 0.3],
        [individual("CL_i", lognormal("CL", "ETA_CL"), "L/h"),
         individual("V_i", lognormal("V", "ETA_V"), "L"),
         individual("KA_i", fx("KA"), "1/h")],
        {"id": "M", "kind": "one_compartment_linear", "administration": "extravascular_first_order",
         "clearance": "CL_i", "volume": "V_i", "absorption_rate": "KA_i"},
        [{"id": "DV", "component": "M", "prediction": "central_concentration",
          "likelihood": {"kind": "combined_normal", "sigma_add": "ADD", "sigma_prop": "PROP"},
          "unit": {"symbol": "mg/L"}}])
    return model


# ---- truths -----------------------------------------------------------------------------------
TRUTHS = {
    # x = C / (10 mg/L); the two responses' shapes.
    "A": {
        "known": lambda x: (np.tanh(x), 0.5 * (np.tanh(x) + np.tanh(x / 4))),
        "null": lambda x: (0.6 * x, 0.4 * x),
        "misspecified": lambda x: (x * np.exp(1 - x), x**2 / (1 + x**2)),
    },
    # x = A / (50 mg), y = B / (50 mg); the two fluxes' shapes.
    "B": {
        "known": lambda x, y: (np.tanh(x), np.tanh(y)),
        "null": lambda x, y: (0.6 * x, 0.6 * y),
        "misspecified": lambda x, y: (x**2 / (1 + x**2), y * np.exp(1 - y)),
    },
    # Central amount over 60 mg and renal function in mL/min; the renal flux's shape.
    "H": {"known": lambda x, r: np.tanh(x) * 0.5 * (1 + np.tanh((r - 75.0) / 30.0))},
    # Body weight in kg; the clearance multiplier.
    "C": {
        "known": lambda wt: 1 + 0.4 * np.tanh((wt - 70.0) / 15.0),
        "null": lambda wt: np.ones_like(np.asarray(wt, dtype=float)),
        "misspecified": lambda wt: 1.3 - 0.6 * ((wt - 70.0) / 25.0) ** 2
        / (1 + ((wt - 70.0) / 25.0) ** 2),
    },
}
CELLS = [("A", "known"), ("A", "null"), ("A", "misspecified"),
         ("B", "known"), ("B", "null"), ("B", "misspecified"), ("H", "known"),
         ("C", "known"), ("C", "null"), ("C", "misspecified")]


# ---- subjects ---------------------------------------------------------------------------------
class Records:
    """The event document of a cohort, a row at a time."""

    def __init__(self, units, covariates=(), series=()):
        self.document = {"schema_version": EVENTS, "units": units}
        if covariates:
            self.document["covariates"] = list(covariates)
        if series:
            self.document["series"] = list(series)
        self.document["records"] = []

    def add(self, subject, time, kind, order=None, **fields):
        records = self.document["records"]
        records.append({"subject": subject, "time": float(time), "order": order,
                        "source_row": len(records), "kind": kind, **fields})


def numeric(i, unit, lower, upper):
    return {"id": i, "value": {"type": "numeric", "unit": unit, "lower": lower, "upper": upper},
            "missingness": {"policy": "forbidden"}}


def cohort_a(shape, subjects, shifted, rng, rec):
    rates = [40.0, 80.0, 160.0, 240.0, 320.0] if shifted else [10.0, 20.0, 40.0, 60.0, 80.0]
    for s in subjects:
        cl = 5.0 * math.exp(rng.normal(0, 0.25))
        level = math.exp(rng.normal(0, 0.2))
        for k, rate in enumerate(rates):
            c = rate / cl
            r1, r2 = shape(c / 10.0)
            rec.add(s, 24.0 * k, "series_event", 0, series="RATE", value=rate)
            for port, value in [("CONC", c * (1 + rng.normal(0, 0.1))),
                                ("R1", 40.0 * level * r1 + rng.normal(0, 3.0)),
                                ("R2", 40.0 * level * r2 + rng.normal(0, 3.0))]:
                rec.add(s, 24.0 * k + 12.0, "observation", endpoint=port, value=float(value))


def solve(field, start, jumps, times):
    """`field` integrated between the jumps, read at `times` (each after any jump at its instant)."""
    y, t, out = np.array(start, dtype=float), 0.0, {}
    for stop in sorted({time for time, _ in jumps} | {times[-1]}):
        if stop > t:
            wanted = [u for u in times if t < u <= stop]
            run = solve_ivp(field, (t, stop), y, method="LSODA", rtol=1e-9, atol=1e-10,
                            t_eval=sorted(set(wanted) | {stop}))
            if not run.success:
                raise RuntimeError(run.message)
            out.update(zip(run.t, run.y.T))
            y, t = run.y[:, -1].copy(), stop
        for time, change in jumps:
            if time == stop:
                y = y + np.asarray(change)
    return np.array([out[u] for u in times])


def cohort_b(shape, subjects, shifted, rng, rec):
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 14.0, 24.0]
    for k, s in enumerate(subjects):
        v1, v2 = 20.0 * math.exp(rng.normal(0, 0.2)), 8.0 * math.exp(rng.normal(0, 0.2))
        doses = [(0.0, 250.0), (12.0, 250.0)] if shifted else [(0.0, [40.0, 80.0, 120.0][k % 3])]

        def field(_, y):
            q1, q2 = shape(y[0] / 50.0, y[1] / 50.0)
            return [-v1 * q1 + v2 * q2, v1 * q1 - v2 * q2]

        path = solve(field, [0.0, 0.0], [(t, [d, 0.0]) for t, d in doses], times)
        for t, d in doses:
            rec.add(s, t, "dose", 0, administration="iv", amount=d)
        for t, row in zip(times, path):
            for port, x in zip(["Y_A", "Y_B"], row):
                sigma = math.hypot(1.0, 0.1 * x)
                rec.add(s, t, "observation", endpoint=port, value=float(x + rng.normal(0, sigma)))


def cohort_h(shape, subjects, shifted, rng, rec):
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 11.0, 13.0, 16.0, 20.0, 24.0]
    for k, s in enumerate(subjects):
        vr = 15.0 * math.exp(rng.normal(0, 0.2))
        before, after = (float(np.round(rng.uniform(15, 130))) for _ in range(2))
        amount = 300.0 if shifted else [60.0, 120.0][k % 2]
        oral = k % 4 >= 2
        first, second = (0, 1) if oral else (1, 0)

        def field(t, y, renal):
            return [-y[0], y[0] - y[1] / 20.0 - vr * shape(y[1] / 60.0, renal)]

        rec.add(s, 0.0, "series_event", 0, series="RENAL", value=before)
        rec.add(s, 12.0, "series_event", 0, series="RENAL", value=after)
        dose = lambda where: [amount, 0.0] if where == 0 else [0.0, amount]
        early = [t for t in times if t < 12.0]
        a = solve(lambda t, y: field(t, y, before), [0.0, 0.0], [(0.0, dose(first))],
                  early + [12.0])
        b = solve(lambda t, y: field(t, y, after), a[-1], [(0.0, dose(second))],
                  [t - 12.0 for t in times if t > 12.0])
        for t, where in [(0.0, first), (12.0, second)]:
            rec.add(s, t, "dose", 1, amount=amount,
                    administration="extravascular" if where == 0 else "iv")
        for t, x in zip(times, np.concatenate([a[:-1, 1], b[:, 1]]) / 20.0):
            sigma = math.hypot(0.05, 0.1 * x)
            rec.add(s, t, "observation", endpoint="DV", value=float(x + rng.normal(0, sigma)))


def cohort_c(shape, subjects, shifted, rng, rec):
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
    for s in subjects:
        wt = float(np.round(rng.uniform(35, 130) if shifted else rng.uniform(45, 100), 1))
        cl = 5.0 * float(shape(wt)) * math.exp(rng.normal(0, 0.2))
        v, ka, dose = 30.0 * math.exp(rng.normal(0, 0.2)), 1.0, 100.0
        k = cl / v
        rec.add(s, 0.0, "covariate_value", covariate="WT", value=wt)
        rec.add(s, 0.0, "dose", 0, administration="extravascular", amount=dose)
        for t in times:
            c = dose * ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))
            sigma = math.hypot(0.02, 0.1 * c)
            rec.add(s, t, "observation", value=float(c + rng.normal(0, sigma)))


TRACKS = {
    "A": {
        "title": "general network: two responses of one concentration",
        "parent": parent_a, "cohort": cohort_a,
        "records": lambda: Records({"time": "h", "amount": "mg", "concentration": "mg/L"},
                                   series=[numeric("RATE", "mg/h", 0.0, 1000.0)]),
        "sites": [{"kind": "output", "id": "RESP1"}, {"kind": "output", "id": "RESP2"}],
        "fit": ["CL", "E1", "E2", "SD_C", "SD_1", "SD_2"],
        "limits": {"layers": 2, "units": 5, "nonzero_slots": 14},
    },
    "B": {
        "title": "neural ODE: a closed two-state exchange",
        "parent": parent_b, "cohort": cohort_b,
        "records": lambda: Records({"time": "h", "amount": "mg", "concentration": "mg/L"}),
        "sites": [{"kind": "derivative", "state": "A"}, {"kind": "derivative", "state": "B"}],
        "fit": ["V1", "V2", "PROP_A", "PROP_B"],
        "limits": {"layers": 2, "units": 6, "nonzero_slots": 16},
    },
    "H": {
        "title": "hybrid dynamics: a renal flux across a step in renal function",
        "parent": parent_h, "cohort": cohort_h,
        "records": lambda: Records({"time": "h", "amount": "mg", "concentration": "mg/L"},
                                   series=[numeric("RENAL", "mL/min", 5.0, 150.0)]),
        "sites": [{"kind": "derivative", "state": "Central"}],
        "fit": ["VR", "V", "PROP"],
        "limits": {"layers": 2, "units": 6, "nonzero_slots": 16},
    },
    "C": {
        "title": "covariate effect: body weight on clearance",
        "parent": parent_c, "cohort": cohort_c,
        "records": lambda: Records({"time": "h", "amount": "mg", "concentration": "mg/L"},
                                   covariates=[numeric("WT", "kg", 20.0, 200.0)]),
        "sites": [{"kind": "individual_parameter", "id": "CL_i"}],
        "fit": ["CL", "V", "PROP"],
        "limits": {"layers": 2, "units": 4, "nonzero_slots": 10},
    },
}


def split(train, held):
    """The subjects by part, named by their part's place and never by their part."""
    names = [f"s{i:03d}" for i in range(1, train + 2 * held + 1)]
    return {"train": names[:train], "visible": names[train:train + held],
            "hidden": names[train + held:]}


def cohort(track, truth, parts, seed):
    """One event document: the training and visible subjects from one design, the hidden ones from
    the shifted one. Each part has its own stream, so the hidden subjects of one seed are the same
    whatever the other parts' sizes."""
    spec = TRACKS[track]
    rec = spec["records"]()
    cell = CELLS.index((track, truth))
    for place, part in enumerate(["train", "visible", "hidden"]):
        rng = np.random.default_rng([447, cell, seed, place])
        with LSODA:
            spec["cohort"](TRUTHS[track][truth], parts[part], part == "hidden", rng, rec)
    return rec.document


# ---- networks ---------------------------------------------------------------------------------
UNITS = {"A": [("C", "mg/L", 10.0)], "B": [("A", "mg", 50.0), ("B", "mg", 50.0)],
         "H": [("CENTRAL", "mg", 60.0), ("RENAL", "mL/min", 30.0)], "C": [("WT", "kg", 15.0)]}
CENTERS = {"RENAL": 75.0, "WT": 70.0}
OUTPUTS = {"A": ["R1", "R2"], "B": ["Q1", "Q2"], "H": ["SATURATION", "RENAL_FRACTION"],
           "C": ["EFFECT"]}


def declaration(track, layers, outputs=None, centers=None, scales=None):
    """A network over the track's inputs; `outputs` maps an output to its `(offset, scale)`."""
    centers, scales, outputs = centers or {}, scales or {}, outputs or {}
    return {
        "id": NETWORK,
        "inputs": [{"id": i, "unit": {"symbol": unit}, "center": centers.get(i, CENTERS.get(i, 0.0)),
                    "scale": scales.get(i, scale)} for i, unit, scale in UNITS[track]],
        "layers": layers,
        "outputs": [{"id": o, "unit": {"symbol": "1"}, "transform": "identity",
                     "offset": outputs.get(o, (0.0, 1.0))[0], "scale": outputs.get(o, (0.0, 1.0))[1]}
                    for o in OUTPUTS[track]],
    }


def dense(rows, activation="tanh", bias=None):
    layer = {"kind": "dense", "width": len(rows), "activation": activation,
             "weights": [{"constant": float(w)} for row in rows for w in row]}
    if bias:
        layer["bias"] = [{"constant": float(b)} for b in bias]
    return layer


def calls(track):
    """The one wiring of each track: where the network's outputs go."""
    if track == "A":
        return [{"site": site, "expression": mul(ind(level), net(o, ind("CSS_i")))}
                for site, level, o in zip(TRACKS["A"]["sites"], ["E1_i", "E2_i"], OUTPUTS["A"])]
    if track == "B":
        q1, q2 = (net(o, st("A"), st("B")) for o in OUTPUTS["B"])
        return [{"site": site, "expression": expression}
                for site, expression in zip(TRACKS["B"]["sites"], exchange(q1, q2))]
    if track == "H":
        inputs = [st("Central"), cov("RENAL")]
        flux = mul(ind("VR_i"), *(net(o, *inputs) for o in OUTPUTS["H"]))
        return [{"site": TRACKS["H"]["sites"][0], "expression": central(flux)}]
    return [{"site": TRACKS["C"]["sites"][0],
             "expression": mul(fx("CL"), net("EFFECT", cov("WT")), exp(eta("ETA_CL")))}]


READS = {"A": [], "B": [], "H": ["RENAL"], "C": ["WT"]}


def evaluate(network, inputs):
    """The declared network in plain NumPy: `inputs` is one row per point, in declared units."""
    h = np.asarray(inputs, dtype=float)
    h = (h - [i["center"] for i in network["inputs"]]) / [i["scale"] for i in network["inputs"]]
    act = {"tanh": np.tanh, "identity": lambda z: z, "expit": lambda z: 1 / (1 + np.exp(-z)),
           "softplus": lambda z: np.logaddexp(0, z)}
    for layer in network["layers"]:
        w = np.array([slot["constant"] for slot in layer["weights"]]).reshape(layer["width"], -1)
        z = h @ w.T
        if layer.get("bias"):
            z = z + [slot["constant"] for slot in layer["bias"]]
        z = act[layer["activation"]](z)
        h = z + h if layer.get("skip") else z
    out = np.stack([np.log1p(np.exp(h[:, j])) if o["transform"] == "positive" else h[:, j]
                    for j, o in enumerate(network["outputs"])], axis=1)
    return [o["offset"] for o in network["outputs"]] + out * [o["scale"] for o in network["outputs"]]


def edit(track, network, digest):
    """The checked edit that puts `network` into the track's parent."""
    probe = {i["id"]: i["center"] + (0.7 + 0.6 * k) * i["scale"]
             for k, i in enumerate(network["inputs"])}
    value = evaluate(network, [list(probe.values())])[0]
    return {"schema_version": "mantra.network-edit/v1alpha1", "base_digest": digest,
            "action": "insert", "network": network, "calls": calls(track), "reads": READS[track],
            "checks": [{"at": probe, "expect": {o["id"]: float(v) for o, v in
                                                zip(network["outputs"], value)},
                        "tolerance": 1e-9}]}


def proposal(name, hypothesis, track, network, digest, purposes=None):
    units = [(l + 1, u) for l, layer in enumerate(network["layers"]) for u in range(layer["width"])]
    purposes = purposes or [f"{hypothesis}: unit {u} of layer {l}" for l, u in units]
    return {"id": name, "hypothesis": hypothesis,
            "units": [{"layer": l, "unit": u, "purpose": p} for (l, u), p in zip(units, purposes)],
            "edit": edit(track, network, digest)}


def hand_written(track):
    """The network the issue itself states for the track (A, B, C), and this study's own for the
    hybrid. In the known cells of A and B it is the truth, so it is a ceiling there and no
    competitor."""
    if track == "A":
        return declaration("A", [dense([[1.0], [0.25]]), dense([[1, 0], [0.5, 0.5]], "identity")])
    if track == "B":
        return declaration("B", [dense([[1, 0], [0, 1]])])
    if track == "H":
        return declaration("H", [dense([[1, 0], [0, 1]])], {"RENAL_FRACTION": (0.5, 0.5)})
    return declaration("C", [dense([[1.0]])], {"EFFECT": (1.0, 0.2)})


def enumerated(track):
    """Eight admissible motifs per track, in a fixed order: the search with no proposer."""
    if track in "AB":
        pairs = [(1, 1), (0.5, 0.5), (2, 2), (1, 0.5), (0.5, 1), (2, 0.5), (0.5, 2), (0.25, 0.25)]
        if track == "A":
            return [declaration("A", [dense([[a], [b]])]) for a, b in pairs]
        return [declaration("B", [dense([[a, 0], [0, b]])]) for a, b in pairs]
    if track == "H":
        return [declaration("H", [dense([[a, 0], [0, 1]])], {"RENAL_FRACTION": (0.5, 0.5)},
                            centers={"RENAL": c}, scales={"RENAL": w})
                for a in (1.0, 0.5) for c in (60.0, 90.0) for w in (20.0, 40.0)]
    return [declaration("C", [dense([[1.0]])], {"EFFECT": (1.0, g)}, scales={"WT": w})
            for g in (0.2, 0.4, -0.2, -0.4) for w in (15.0, 30.0)]


def simple_equation(track):
    """The prespecified conventional model: its package and the parameters it frees beyond the
    track's own."""
    model = TRACKS[track]["parent"]()
    m = model["scientific_model"]
    if track == "A":
        m["parameters"] += [parameter("C50_1", 10.0, "mg/L"), parameter("C50_2", 20.0, "mg/L")]
        for port, level, c50 in zip(m["interface"]["outputs"][1:], ["E1_i", "E2_i"],
                                    ["C50_1", "C50_2"]):
            port["expression"] = div(mul(ind(level), ind("CSS_i")), add(fx(c50), ind("CSS_i")))
        return model, ["C50_1", "C50_2"]
    if track == "B":
        m["parameters"] += [parameter("KM1", 50.0, "mg"), parameter("KM2", 50.0, "mg")]
        m["components"][0]["derivatives"] = exchange(
            *(div(st(s), add(fx(k), st(s))) for s, k in [("A", "KM1"), ("B", "KM2")]))
        return model, ["KM1", "KM2"]
    if track == "H":
        m["parameters"] += [parameter("KM", 60.0, "mg"), parameter("R0", 90.0, "mL/min")]
        m["components"][0]["derivatives"][1] = central(
            mul(ind("VR_i"), div(st("Central"), add(fx("KM"), st("Central"))),
                div(cov("RENAL"), fx("R0"))))
        return model, ["KM"]
    m["parameters"] += [parameter("WT0", 70.0, "kg"), parameter("POWER", 0.5, "1", "real")]
    m["individual_parameters"][0]["expression"] = mul(
        fx("CL"), {"op": "pow", "base": div(cov("WT"), fx("WT0")), "exponent": fx("POWER")},
        exp(eta("ETA_CL")))
    return model, ["POWER"]


def trained_network(track, seed):
    """The hand-written network's shape with every slot a free parameter, drawn small."""
    model = TRACKS[track]["parent"]()
    m = model["scientific_model"]
    network = copy.deepcopy(hand_written(track))
    rng = np.random.default_rng([447, ord(track), seed])
    free = []
    for l, layer in enumerate(network["layers"], 1):
        for slots in (layer["weights"], layer.get("bias", [])):
            for k, _ in enumerate(slots):
                i = f"{NETWORK}_L{l}_W{k}"
                m["parameters"].append(parameter(i, float(rng.normal(0.5, 0.25)), "1", "real"))
                slots[k] = {"parameter": i}
                free.append(i)
    m["networks"] = [network]
    for call in calls(track):
        site, expression = call["site"], call["expression"]
        if site["kind"] == "output":
            next(o for o in m["interface"]["outputs"] if o["id"] == site["id"])[
                "expression"] = expression
        elif site["kind"] == "derivative":
            component = m["components"][0]
            component["derivatives"][component["compartments"].index(site["state"])] = expression
        else:
            next(p for p in m["individual_parameters"] if p["id"] == site["id"])[
                "expression"] = expression
    return model, free


def write(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())
