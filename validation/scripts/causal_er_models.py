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
