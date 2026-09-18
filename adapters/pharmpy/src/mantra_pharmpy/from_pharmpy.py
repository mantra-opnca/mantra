"""Translation from PharmPy Model AST to MANTRA model IR and JSON packages.
"""

from __future__ import annotations

import math
from typing import Any
import sympy

from pharmpy.model import JointNormalDistribution, Model, NormalDistribution

from .expr import sympy_to_mantra_ast
from .ir import (
    ComponentIR,
    EndpointIR,
    IndividualParameterIR,
    LikelihoodIR,
    MantraModelIR,
    ParameterIR,
    RandomEffectBlockIR,
    dump_mantra_ir,
)


def from_pharmpy(
    model: Model,
    target_schema: str = "mantra.model-package/v1alpha5",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a PharmPy Model object into a MANTRA model package dictionary.

    Returns:
        (mantra_package, translation_certificate)
    """
    certificate_entries: list[dict[str, str]] = []
    source_map: dict[str, Any] = {
        "parameters": {},
        "random_effects": {},
        "individual_parameters": {},
        "components": {},
        "endpoints": {},
    }

    symbol_types: dict[str, str] = {}

    # 0. Inter-occasion variability is not translated. PharmPy encodes IOV as dataset-column
    # (OCC) Piecewise selections; MANTRA occasions are event-triggered, so reject explicitly
    # rather than failing incidentally or reading IOV etas as IIV.
    if hasattr(model, "random_variables") and model.random_variables.iov:
        certificate_entries.append(
            {
                "construct": "random_variables.iov",
                "class": "unsupported",
                "explanation": "inter-occasion variability (IOV) random variables are not translated",
            }
        )
        raise ValueError(
            "unsupported inter-occasion variability: " + ", ".join(model.random_variables.iov.names)
        )

    # 1. Random variables (IIV)
    re_blocks: list[RandomEffectBlockIR] = []
    iiv_param_names: set[str] = set()

    if hasattr(model, "random_variables") and model.random_variables.iiv:
        iiv = model.random_variables.iiv
        for idx, dist in enumerate(iiv):
            if isinstance(dist, NormalDistribution):
                eff_name = dist.names[0]
                symbol_types[eff_name] = "random_effect"
                var_expr = dist.variance
                # Get numerical variance
                cov_val = 0.1
                if hasattr(var_expr, "name") and var_expr.name in model.parameters:
                    cov_val = float(model.parameters[var_expr.name].init)
                    iiv_param_names.add(var_expr.name)
                elif isinstance(var_expr, (int, float)):
                    cov_val = float(var_expr)

                re_blocks.append(
                    RandomEffectBlockIR(
                        id=f"IIV_{eff_name}" if len(iiv) > 1 else "IIV",
                        effects=[eff_name],
                        covariance=[[cov_val]],
                    )
                )
                source_map["random_effects"][eff_name] = eff_name
            elif isinstance(dist, JointNormalDistribution):
                effects = list(dist.names)
                for eff in effects:
                    symbol_types[eff] = "random_effect"
                    source_map["random_effects"][eff] = eff

                cov_mat: list[list[float]] = []
                n_eff = len(effects)
                for r in range(n_eff):
                    row: list[float] = []
                    for c in range(n_eff):
                        elem = dist.variance[r, c]
                        val = 0.0
                        elem_sympy = elem._sympy_() if hasattr(elem, "_sympy_") else elem
                        if hasattr(elem_sympy, "name") and elem_sympy.name in model.parameters:
                            val = float(model.parameters[elem_sympy.name].init)
                            iiv_param_names.add(elem_sympy.name)
                        elif isinstance(elem_sympy, (int, float)):
                            val = float(elem_sympy)
                        elif elem_sympy.is_Number:
                            val = float(elem_sympy)
                        row.append(val)
                    cov_mat.append(row)

                re_blocks.append(
                    RandomEffectBlockIR(
                        id=f"IIV_{idx+1}" if len(iiv) > 1 else "IIV",
                        effects=effects,
                        covariance=cov_mat,
                    )
                )

    # 2. Identify statements: individual parameters vs ODEs vs outputs
    indiv_params: list[IndividualParameterIR] = []
    cs_statement = None
    y_assignment = None
    ipred_assignment = None

    for s in model.statements:
        if hasattr(s, "ode_system") or s.__class__.__name__ == "CompartmentalSystem":
            cs_statement = s
        elif hasattr(s, "symbol"):
            if s.symbol.name == "Y":
                y_assignment = s
            elif s.symbol.name in ("IPRED", "PRED"):
                ipred_assignment = s
            elif hasattr(s, "expression"):
                # Individual parameter assignment
                ip_id = s.symbol.name
                symbol_types[ip_id] = "individual"
                source_map["individual_parameters"][ip_id] = ip_id

    # Add parameters
    parameters: list[ParameterIR] = []
    # Identify residual parameters from Y assignment if possible
    residual_param_names: set[str] = set()
    if y_assignment:
        y_expr = y_assignment.expression._sympy_() if hasattr(y_assignment.expression, "_sympy_") else y_assignment.expression
        for free_symb in y_expr.free_symbols:
            if free_symb.name in model.parameters and free_symb.name not in ("IPRED", "Y"):
                residual_param_names.add(free_symb.name)

    for p in model.parameters:
        if p.name in iiv_param_names:
            continue
        if p.name.endswith("_VAR") and p.fix and p.init == 1.0:
            continue
        if p.name.startswith("sigma") and p.fix and p.init == 1.0:
            continue

        symbol_types[p.name] = "fixed"
        source_map["parameters"][p.name] = p.name
        role = "residual" if (p.name in residual_param_names or "SIGMA" in p.name or "sigma" in p.name) else "structural"
        domain = "positive"
        if p.lower == 0.0:
            domain = "nonnegative" if role == "residual" else "positive"

        lower_val = None
        if p.lower is not None:
            fl = float(p.lower)
            if not math.isinf(fl):
                lower_val = fl
        upper_val = None
        if p.upper is not None:
            fu = float(p.upper)
            if not math.isinf(fu):
                upper_val = fu
        # A finite nonzero lower bound with no upper bound is MANTRA's `greater_than` domain;
        # mapping it to "positive" would silently move the bound to 0. `greater_than` is rejected
        # for residual parameters, so those keep the positive/nonnegative mapping.
        if role == "structural" and lower_val not in (None, 0.0) and upper_val is None:
            domain = "greater_than"

        parameters.append(
            ParameterIR(
                id=p.name,
                value=float(p.init),
                lower=lower_val,
                upper=upper_val,
                fix=bool(p.fix),
                domain=domain,
                role=role,
            )
        )

    # Now convert individual parameter assignments
    for s in model.statements:
        if hasattr(s, "symbol") and s.symbol.name not in ("Y", "IPRED", "PRED") and hasattr(s, "expression") and s != cs_statement:
            ip_id = s.symbol.name
            ast_expr = sympy_to_mantra_ast(s.expression, symbol_types)
            indiv_params.append(
                IndividualParameterIR(
                    id=ip_id,
                    unit=None,
                    expression=ast_expr,
                )
            )

    # 3. Reconstruct Component
    components: list[ComponentIR] = []
    cs = cs_statement or getattr(model.statements, "ode_system", None)

    if cs is not None and hasattr(cs, "compartment_names"):
        comp_names = list(cs.compartment_names)
        has_depot = any("DEPOT" in name.upper() for name in comp_names)
        peripherals = [name for name in comp_names if "PERIPHERAL" in name.upper()]

        central_comp = cs.find_compartment("CENTRAL")
        has_infusion = False
        if central_comp and hasattr(central_comp, "doses"):
            from pharmpy.model import Infusion
            has_infusion = any(isinstance(d, Infusion) for d in central_comp.doses)

        if has_depot:
            route = "extravascular_first_order"
        elif has_infusion:
            route = "infusion"
        else:
            route = "iv_bolus"

        if not peripherals:
            # 1-compartment model
            # Look for absorption rate
            ka_name = "Ka"
            cl_name = "CL"
            v_name = "V"

            for ip in indiv_params:
                name_upper = ip.id.upper()
                if "KA" in name_upper or "MAT" in name_upper:
                    ka_name = ip.id
                elif "CL" in name_upper:
                    cl_name = ip.id
                elif "V" in name_upper or "VC" in name_upper:
                    v_name = ip.id

            props = {
                "administration": route,
                "clearance": cl_name,
                "volume": v_name,
            }
            if has_depot:
                props["absorption_rate"] = ka_name

            components.append(ComponentIR(kind="one_compartment_linear", id="PK", properties=props))
            certificate_entries.append(
                {
                    "construct": "one_compartment_linear_pk",
                    "class": "exact",
                    "explanation": "reconstructed one-compartment linear PK structure",
                }
            )
        else:
            # Mammillary linear model
            cl_name = "CL"
            v_name = "V"
            for ip in indiv_params:
                if "CL" in ip.id.upper():
                    cl_name = ip.id
                elif "V" in ip.id.upper() and not any(p_name in ip.id.upper() for p_name in ("VP", "V2", "V3")):
                    v_name = ip.id

            peri_list: list[dict[str, str]] = []
            for idx, p_name in enumerate(peripherals, start=1):
                q_id = f"Q{idx}"
                vp_id = f"V{idx+1}"
                for ip in indiv_params:
                    if f"Q{idx}" in ip.id.upper() or f"QP{idx}" in ip.id.upper():
                        q_id = ip.id
                    elif f"V{idx+1}" in ip.id.upper() or f"VP{idx}" in ip.id.upper():
                        vp_id = ip.id
                peri_list.append({"clearance": q_id, "volume": vp_id})

            if route == "extravascular_first_order":
                dosing: dict[str, Any] = {
                    "mode": "depot",
                    "depots": [{"rate_constant": "Ka", "dosing": "bolus", "dose_fraction": None}],
                }
            elif route == "infusion":
                dosing = {"mode": "direct", "route": "infusion"}
            else:
                dosing = {"mode": "direct", "route": "iv_bolus"}

            props = {
                "dosing": dosing,
                "central_clearance": cl_name,
                "central_volume": v_name,
                "peripherals": peri_list,
            }

            components.append(ComponentIR(kind="mammillary_linear", id="PK", properties=props))
            certificate_entries.append(
                {
                    "construct": "mammillary_linear_pk",
                    "class": "exact",
                    "explanation": f"reconstructed mammillary linear PK with {len(peripherals)} peripheral compartments",
                }
            )
    else:
        # Fallback to generic ODE
        components.append(
            ComponentIR(
                kind="generic_ode",
                id="PK",
                properties={"compartments": ["Central"], "derivatives": []},
            )
        )

    # 4. Endpoints & Residual Likelihood
    endpoints: list[EndpointIR] = []
    lh_kind = "combined_normal"
    lh_props: dict[str, Any] = {}

    sig_add_cand = None
    sig_prop_cand = None
    for p in parameters:
        if "ADD" in p.id.upper():
            sig_add_cand = p.id
        elif "PROP" in p.id.upper():
            sig_prop_cand = p.id

    if sig_add_cand and sig_prop_cand:
        lh_kind = "combined_normal"
        lh_props = {"sigma_add": sig_add_cand, "sigma_prop": sig_prop_cand}
    elif sig_add_cand:
        lh_kind = "additive_normal"
        lh_props = {"sigma_add": sig_add_cand}
    elif sig_prop_cand:
        lh_kind = "proportional_normal"
        lh_props = {"sigma_prop": sig_prop_cand}
    else:
        lh_kind = "combined_normal"
        lh_props = {"sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}

    endpoints.append(
        EndpointIR(
            id="DV",
            component="PK",
            prediction="central_concentration",
            likelihood=LikelihoodIR(kind=lh_kind, properties=lh_props),
        )
    )

    import json
    mantra_meta = {}
    if hasattr(model, "description") and model.description and model.description.startswith("MANTRA-METADATA:"):
        try:
            mantra_meta = json.loads(model.description[len("MANTRA-METADATA:"):])
        except Exception:
            pass

    param_units = mantra_meta.get("param_units", {})
    indiv_units = mantra_meta.get("indiv_units", {})
    cap_reqs = mantra_meta.get("capability_requirements", [])

    for p in parameters:
        if p.id in param_units:
            p.unit = param_units[p.id]

    for ip in indiv_params:
        if ip.id in indiv_units:
            ip.unit = indiv_units[ip.id]

    if "components" in mantra_meta:
        components = [
            ComponentIR(kind=c["kind"], id=c["id"], properties=c.get("properties", {}))
            for c in mantra_meta["components"]
        ]
    if "endpoints" in mantra_meta:
        endpoints = [
            EndpointIR(
                id=e["id"],
                component=e["component"],
                prediction=e["prediction"],
                likelihood=LikelihoodIR(
                    kind=e["likelihood"]["kind"],
                    properties={k: v for k, v in e["likelihood"].items() if k != "kind"},
                ),
            )
            for e in mantra_meta["endpoints"]
        ]

    mantra_ir = MantraModelIR(
        id=model.name or "reconstructed_model",
        schema_version=target_schema,
        parameters=parameters,
        random_effects=re_blocks,
        individual_parameters=indiv_params,
        components=components,
        endpoints=endpoints,
        capability_requirements=cap_reqs,
    )

    package = dump_mantra_ir(mantra_ir, target_schema=target_schema)

    certificate = {
        "adapter": "mantra-pharmpy",
        "adapter_version": "0.2.0",
        "accepted": True,
        "entries": certificate_entries,
        "source_map": source_map,
    }

    return package, certificate
