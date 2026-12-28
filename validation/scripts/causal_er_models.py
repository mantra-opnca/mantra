"""The popPK model packages of the causal exposure-response study (issue #281).

A one-compartment IV bolus model with log-normal variability on clearance and volume and a
proportional error, as SI B fits. The PK-mediated scenario's clearance reads the observed biomarker
`B` as a step-forward series covariate, `CL_i = CL * 2^(PHI (B - 1)) * exp(ETA_CL)`: the paper's
`CL0 * 2^(-phiB (B0med - B))` with the population median `B0med = exp(0) = 1` as the declared
reference (SI B estimates it as the sample median; a reference is a reparameterization of `CL`).
The dose-mediated scenario's clearance reads no biomarker: the paper starts its `phiB` at `exp(-99)`.
"""


def _unit(symbol):
    return {"symbol": symbol}


def _param(pid, value, unit, domain, role="structural"):
    return {"id": pid, "value": value, "unit": _unit(unit), "domain": domain, "role": role}


def _fixed(pid):
    return {"op": "fixed", "id": pid}


def _exp(arg):
    return {"op": "exp", "arg": arg}


def _eta(pid):
    return {"op": "random_effect", "id": pid}


def model_package(scenario, cl=10.0, v=14.4, phi=1.0, omega_cl=None, omega_v=0.01, sigma=0.05):
    """The scenario's popPK package at the given starting values."""
    if omega_cl is None:
        omega_cl = 0.04 if scenario == "dose" else 0.01
    parameters = [
        _param("CL", cl, "L/h", "positive"),
        _param("V", v, "L", "positive"),
        _param("SIGMA_PROP", sigma, "1", "nonnegative", "residual"),
    ]
    clearance = [_fixed("CL"), _exp(_eta("ETA_CL"))]
    requirements = ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"]
    if scenario == "pk":
        parameters.insert(2, _param("PHI", phi, "1", "positive"))
        clearance.insert(
            1,
            {
                "op": "pow",
                "base": {"op": "constant", "value": 2.0},
                "exponent": {
                    "op": "multiply",
                    "args": [
                        _fixed("PHI"),
                        {
                            "op": "subtract",
                            "left": {"op": "covariate", "id": "B"},
                            "right": {"op": "constant", "value": 1.0},
                        },
                    ],
                },
            },
        )
        requirements.append("covariate.time_varying")
    model = {
        "id": f"causal-er-{scenario}-pk",
        "parameters": parameters,
        "random_effects": [
            {
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_V"],
                "covariance": [[omega_cl, 0.0], [0.0, omega_v]],
            }
        ],
        "individual_parameters": [
            {"id": "CL_i", "unit": _unit("L/h"), "expression": {"op": "multiply", "args": clearance}},
            {
                "id": "V_i",
                "unit": _unit("L"),
                "expression": {"op": "multiply", "args": [_fixed("V"), _exp(_eta("ETA_V"))]},
            },
        ],
        "components": [
            {
                "kind": "one_compartment_linear",
                "id": "PK",
                "administration": "iv_bolus",
                "clearance": "CL_i",
                "volume": "V_i",
            }
        ],
        "endpoints": [
            {
                "id": "CP",
                "component": "PK",
                "prediction": "central_concentration",
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"},
            }
        ],
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": requirements,
        "extensions": {},
    }


def _cov(cid):
    return {"op": "covariate", "id": cid}


def _const(value):
    return {"op": "constant", "value": value}


def _mul(*args):
    return {"op": "multiply", "args": list(args)}


def _add(*args):
    return {"op": "add", "args": list(args)}


def _sub(left, right):
    return {"op": "subtract", "left": left, "right": right}


def _div(numerator, denominator):
    return {"op": "divide", "numerator": numerator, "denominator": denominator}


def joint_package(intervention=False, cl=10.0, v=14.4, kb=0.3, ie50=1.2, b0=1.0, h0=0.05, be=0.5,
                  bb=1.0, omega_cl=0.09, omega_v=0.01, omega_b0=0.25, sigma_c=0.15, sigma_b=0.10):
    """The joint PK-biomarker-event package of the continuous-time study (issue #338,
    `causal_er_joint_dgp.py`): a `generic_ode` with the drug amount `A` and the biomarker `B`,

        dA/dt = -(CL_i / V_i) A,   dB/dt = KB (B0_i / (1 + X / IE50) - B),   B(0) = B0_i,

    `CONC = A / V_i`, `BIO = B` and the hazard `HAZ = H0 exp(BE (X - 1) + BB (1 - B))` read by the
    `time_to_event` endpoint `EVT` (end of follow-up `FU`). `X` is the concentration in the fitted
    package and the covariate `E` in the intervention package (`intervention=True`), which is the
    same package otherwise: the joint route writes the fitted estimates into it by id.
    """
    x = _cov("E") if intervention else _div({"op": "state", "id": "A"}, {"op": "individual", "id": "V_i"})
    parameters = [
        _param("CL", cl, "L/h", "positive"),
        _param("V", v, "L", "positive"),
        _param("KB", kb, "1/h", "positive"),
        _param("IE50", ie50, "mg/L", "positive"),
        # `BPOP`, not `B0`: the events carry the observed baseline biomarker as the covariate `B0`,
        # and a parameter of the same id collides with it when the plan is bound.
        _param("BPOP", b0, "1", "positive"),
        _param("H0", h0, "1/h", "positive"),
        _param("BE", be, "L/mg", "real"),
        _param("BB", bb, "1", "real"),
        _param("SIGMA_C", sigma_c, "1", "nonnegative", "residual"),
        _param("SIGMA_B", sigma_b, "1", "nonnegative", "residual"),
    ]
    model = {
        "id": "causal-er-joint-intervention" if intervention else "causal-er-joint",
        "parameters": parameters,
        "random_effects": [
            {
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_B0"],
                "covariance": [[omega_cl, 0.0], [0.0, omega_b0]],
            }
        ],
        "individual_parameters": [
            {"id": "CL_i", "unit": _unit("L/h"), "expression": _mul(_fixed("CL"), _exp(_eta("ETA_CL")))},
            {"id": "V_i", "unit": _unit("L"), "expression": _fixed("V")},
            {"id": "B0_i", "unit": _unit("1"), "expression": _mul(_fixed("BPOP"), _exp(_eta("ETA_B0")))},
        ],
        "components": [
            {
                "kind": "generic_ode",
                "id": "JOINT",
                "compartments": ["A", "B"],
                "derivatives": [
                    _mul({"op": "negate", "arg": _div({"op": "individual", "id": "CL_i"}, {"op": "individual", "id": "V_i"})},
                         {"op": "state", "id": "A"}),
                    _mul(_fixed("KB"), _sub(_div({"op": "individual", "id": "B0_i"}, _add(_const(1.0), _div(x, _fixed("IE50")))),
                                            {"op": "state", "id": "B"})),
                ],
                "initial_state": {"B": {"source": "individual", "id": "B0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "A"},
            }
        ],
        "interface": {
            "outputs": [
                {"id": "CONC", "expression": _div({"op": "state", "id": "A"}, {"op": "individual", "id": "V_i"})},
                {"id": "BIO", "expression": {"op": "state", "id": "B"}},
                {"id": "HAZ", "expression": _mul(_fixed("H0"), _exp(_add(
                    _mul(_fixed("BE"), _sub(x, _const(1.0))),
                    _mul(_fixed("BB"), _sub(_const(1.0), {"op": "state", "id": "B"})))))},
            ]
        },
        "endpoints": [
            {"id": "CONC", "component": "JOINT", "prediction": {"output": {"id": "CONC"}},
             "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_C"}},
            {"id": "BIO", "component": "JOINT", "prediction": {"output": {"id": "BIO"}},
             "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_B"}},
            {"id": "EVT", "component": "JOINT", "prediction": {"output": {"id": "HAZ"}},
             "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}},
        ],
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": ["iiv.lognormal", "pk.generic_ode"],
        "extensions": {},
    }
