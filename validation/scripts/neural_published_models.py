"""Issue #448, arm A: the MANTRA packages and event documents of the low-dimensional neural ODE.

Three writings of one right-hand side (see `neural_published_reference.py` for the equations):

- `scalar_package(..., activation="softplus")`: every weight an explicit scalar, so it may carry an
  additive random effect (a network weight slot may not). This is the form that is fitted.
- `scalar_package(..., activation="relu")`: the same with the scalar `relu` operator, for simulation.
- `dense_package`: four declared networks with softplus units and no random effects, the comparison
  for the zero-variability reduction.

A smooth unit is `s * softplus(z / s)`, a different activation from the source's ReLU. Weights are
plain numbers in the source's units (mg/kg, mg/L, h), so the depot is an amount per kg and the
central state is a concentration.
"""

import numpy as np

from neural_published_reference import NETWORKS, UNITS, NAMES

STATES = {"depot": ("Depot", "ONE_MG_PER_KG"), "central": ("Central", "ONE_MG_PER_L")}


# One of each unit, as an individual parameter with a literal value: a literal takes the unit it is
# declared in, and nothing here is estimated.
ONES = {"ONE_H": "h", "ONE_MG_PER_KG": "mg/kg", "ONE_MG_PER_L": "mg/L"}


# CENTRAL_UNIT: a predicted compartment's declared unit must be the event document's amount unit,
# and here the central state is a concentration, so its unit and the endpoint's are left undeclared
# (`inspect-model` lists them as unverified) and the right-hand side is checked against an
# independent solver instead.


def number(value):
    return {"op": "constant", "value": float(value)}


def fixed(name):
    return {"op": "fixed", "id": name}


def individual(name):
    return {"op": "individual", "id": name}


def times(*args):
    return {"op": "multiply", "args": list(args)}


def plus(*args):
    return {"op": "add", "args": list(args)}


def minus(left, right):
    return {"op": "subtract", "left": left, "right": right}


def over(numerator, denominator):
    return {"op": "divide", "numerator": numerator, "denominator": denominator}


def exp(arg):
    return {"op": "exp", "arg": arg}


def eta(name):
    return {"op": "random_effect", "id": name}


def input_of(reads):
    """The network's input as a plain number."""
    if reads == "time":
        return over({"op": "time", "unit": {"symbol": "h"}}, individual("ONE_H"))
    state, one = STATES[reads]
    return over({"op": "state", "id": state}, individual(one))


DOSE = individual("DOSE_i")  # mg/kg, as a plain number


def balances(flux):
    """The two derivatives from the four networks' outputs (plain numbers)."""
    def absorbed():
        return plus(times(DOSE, flux("AT")), flux("AA"))
    depot_rate = over(individual("ONE_MG_PER_KG"), individual("ONE_H"))
    central_rate = over(individual("ONE_MG_PER_L"), individual("ONE_H"))
    return [times(number(-1), depot_rate, absorbed()),
            times(central_rate, plus(absorbed(), flux("CC"), times(DOSE, flux("CT"))))]


def package(model_id, parameters, omegas, individuals, component, requirements, networks=None):
    """`omegas` is {effect: variance}. The covariance is declared diagonal: every correlation is a
    structural zero, never an estimate that starts at zero."""
    effects = list(omegas)
    model = {
        "id": model_id,
        "parameters": parameters + [
            {"id": "SIGMA_ADD", "value": 0.5, "unit": {"symbol": "mg/L"}, "domain": "nonnegative",
             "role": "residual"},
            {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative",
             "role": "residual"}],
        "random_effects": [{
            "id": "IIV", "effects": effects, "covariance": np.diag(list(omegas.values())).tolist(),
            "structure": {"kind": "block_diagonal", "blocks": [[e] for e in effects]}}]
        if effects else [],
        "individual_parameters": individuals,
        "components": [component],
        "endpoints": [{"id": "DV", "component": "PK",
                       "prediction": {"compartment": {"id": "Central"}},
                       "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD",
                                      "sigma_prop": "SIGMA_PROP"}}]}
    if networks:
        model["networks"] = networks
    return {"schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
            "capability_requirements": requirements, "scientific_model": model}


def shared_definitions():
    return [{"id": k, "unit": {"symbol": u}, "expression": number(1)} for k, u in ONES.items()] + [
        {"id": "DOSE_i", "unit": {"symbol": "1"}, "expression": {"op": "covariate", "id": "DOSE"}}]


def neural_component(derivatives):
    return {"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
            "state_units": {"Depot": {"symbol": "mg/kg"}},  # see CENTRAL_UNIT
            "derivatives": derivatives,
            "dosing": {"mode": "routes", "extravascular": {"kind": "direct",
                                                           "compartment": "Depot"}}}


def weight_parameters(values):
    return [{"id": n, "value": float(v), "unit": {"symbol": "1"}, "domain": "real",
             "role": "structural"} for n, v in zip(NAMES, values, strict=True)]


def scalar_package(values, activation="softplus", scale=0.01, random=(), sd=0.1):
    """`random`: the weights with an additive random effect `W + ETA_W`, each of SD `sd` (one number
    or {name: SD}). The source gives every weight one."""
    def weight(name):
        return individual(f"{name}_i") if name in random else fixed(name)

    def unit(z):
        if activation == "relu":
            return {"op": "relu", "arg": z}
        return times(number(scale), {"op": "softplus", "arg": over(z, number(scale))})

    reads = {net: (source, output_bias) for net, source, output_bias in NETWORKS}

    def flux(net):
        source, output_bias = reads[net]
        terms = []
        for i in range(1, UNITS + 1):
            w = weight(f"{net}_W1_{i}")
            slope = times(number(-1), w, w) if source == "time" else w
            terms.append(times(weight(f"{net}_W2_{i}"),
                               unit(plus(times(slope, input_of(source)), weight(f"{net}_B1_{i}")))))
        return plus(*terms, *([weight(f"{net}_B2")] if output_bias else []))

    sds = sd if isinstance(sd, dict) else dict.fromkeys(random, sd)
    individuals = [{"id": f"{n}_i", "unit": {"symbol": "1"},
                    "expression": plus(fixed(n), eta(f"ETA_{n}"))} for n in random]
    requirements = ["pk.generic_ode", "route.extravascular"]
    return package(f"low-dimensional-neural-ode-{activation}", weight_parameters(values),
                   {f"ETA_{n}": sds[n] ** 2 for n in random},
                   shared_definitions() + individuals,
                   neural_component(balances(flux)), requirements)


def dense_package(values, scale=0.01):
    """The same smooth law at the same values as four declared networks: the hidden unit
    `softplus((w x + b) / s)` and the output weight `s w2`. A time network's slot holds `-w^2 / s`,
    so its sign is no longer guaranteed if it is fitted: this form is for evaluation only."""
    p, networks, parameters = dict(zip(NAMES, values, strict=True)), [], []

    def slot(name, value):
        parameters.append({"id": name, "value": float(value), "unit": {"symbol": "1"},
                           "domain": "real", "role": "structural"})
        return {"parameter": name}

    for net, source, output_bias in NETWORKS:
        w1 = [p[f"{net}_W1_{i}"] for i in range(1, UNITS + 1)]
        hidden = {"kind": "dense", "width": UNITS, "activation": "softplus",
                  "weights": [slot(f"{net}_L1_W{i}", (-w * w if source == "time" else w) / scale)
                              for i, w in enumerate(w1)],
                  "bias": [slot(f"{net}_L1_B{i}", p[f"{net}_B1_{i + 1}"] / scale)
                           for i in range(UNITS)]}
        output = {"kind": "dense", "width": 1, "activation": "identity",
                  "weights": [slot(f"{net}_L2_W{i}", p[f"{net}_W2_{i + 1}"] * scale)
                              for i in range(UNITS)]}
        if output_bias:
            output["bias"] = [slot(f"{net}_L2_B0", p[f"{net}_B2"])]
        networks.append({
            "id": net, "inputs": [{"id": "X", "unit": {"symbol": "1"}, "center": 0.0, "scale": 1.0}],
            "layers": [hidden, output],
            "outputs": [{"id": "OUT", "unit": {"symbol": "1"}, "transform": "identity",
                         "offset": 0.0, "scale": 1.0}]})
    sources = {net: source for net, source, _ in NETWORKS}

    def flux(net):
        return {"op": "network", "network": net, "output": "OUT", "inputs": [input_of(sources[net])]}

    return package("low-dimensional-neural-ode-dense", parameters, {}, shared_definitions(),
                   neural_component(balances(flux)),
                   ["pk.generic_ode", "route.extravascular", "model.neural_network"], networks)


MECHANISTIC = {"Ka": (1.5, "1/h"), "CL": (0.04, "L/kg/h"), "V1": (0.3, "L/kg"), "Q": (0.05, "L/kg/h"),
               "V2": (0.15, "L/kg")}


def mechanistic_package(values=None, sd=0.3):
    """The source's comparator: two compartments, first-order absorption, log-normal variability.
    The source states no more than that, so which parameters vary is this study's choice."""
    values = values or {k: v for k, (v, _) in MECHANISTIC.items()}
    parameters = [{"id": k, "value": float(values[k]), "unit": {"symbol": u}, "domain": "positive",
                   "role": "structural"} for k, (_, u) in MECHANISTIC.items()]
    individuals = [{"id": f"{k}_i", "unit": {"symbol": u},
                    "expression": times(fixed(k), exp(eta(f"ETA_{k}")))
                    if sd else fixed(k)} for k, (_, u) in MECHANISTIC.items()]
    depot, central, peripheral = ({"op": "state", "id": s} for s in ("Depot", "Central", "Peripheral"))
    ka, cl, v1, q, v2 = (individual(f"{k}_i") for k in MECHANISTIC)
    # Central and Peripheral are concentrations, so the endpoint reads Central as the neural model's.
    exchange = times(q, minus(central, peripheral))
    component = {"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central", "Peripheral"],
                 "state_units": {"Depot": {"symbol": "mg/kg"}},  # see CENTRAL_UNIT
                 "derivatives": [
                     times(number(-1), ka, depot),
                     over(minus(times(ka, depot), plus(times(cl, central), exchange)), v1),
                     over(exchange, v2)],
                 "dosing": {"mode": "routes", "extravascular": {"kind": "direct",
                                                                "compartment": "Depot"}}}
    omegas = {f"ETA_{k}": sd ** 2 for k in MECHANISTIC} if sd else {}
    return package("oral-two-compartment-per-kg", parameters, omegas, individuals, component,
                   ["pk.generic_ode", "route.extravascular"] + (["iiv.lognormal"] if sd else []))


def with_values(model, estimates):
    """A copy of `model` whose parameters named in `estimates` take those values."""
    science = dict(model["scientific_model"])
    science["parameters"] = [dict(p, value=float(estimates.get(p["id"], p["value"])))
                             for p in science["parameters"]]
    return dict(model, scientific_model=science)


def event_document(subjects, dose_covariate=True):
    """`subjects` is [{id, dose, times, values}]. The neural model reads the dose as a covariate too;
    the mechanistic model has no such covariate, so its document leaves the record out. A value
    of None is a missing record, so a held-out observation can be asked for without being shown."""
    records, row = [], 0
    for s in subjects:
        for record in ({"kind": "covariate_value", "covariate": "DOSE", "value": float(s["dose"])},
                       {"kind": "dose", "administration": "extravascular",
                        "amount": float(s["dose"])}):
            if record["kind"] == "covariate_value" and not dose_covariate:
                continue
            records.append({"subject": str(s["id"]), "time": 0.0, "source_row": row,
                            "order": 0 if record["kind"] == "dose" else None, **record})
            row += 1
        for t, y in zip(s["times"], s["values"], strict=True):
            record = {"subject": str(s["id"]), "time": float(t), "order": None, "source_row": row}
            records.append(record | ({"kind": "missing_observation"} if y is None or np.isnan(y)
                                     else {"kind": "observation", "value": float(y)}))
            row += 1
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg/kg", "concentration": "mg/L"},
                "records": records}
    if dose_covariate:
        document["covariates"] = [{"id": "DOSE", "value": {"type": "numeric", "unit": "mg/kg",
                                                           "lower": 0.0, "upper": 10.0},
                                   "missingness": {"policy": "forbidden"}}]
    return document
