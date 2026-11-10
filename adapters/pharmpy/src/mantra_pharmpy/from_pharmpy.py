"""Translation from PharmPy Model AST to MANTRA model IR and JSON packages.
"""

from __future__ import annotations

import math
from typing import Any
import sympy

from pharmpy.model import JointNormalDistribution, Model, NormalDistribution

from . import units
from .expr import KnownSymbols, sympy_to_mantra_ast
from .ir import (
    ComponentIR,
    EndpointIR,
    IndividualParameterIR,
    LikelihoodIR,
    MantraModelIR,
    ParameterIR,
    RandomEffectBlockIR,
    dump_mantra_ir,
    held_parameter_request_from_ir,
)


def _time_symbols(model: Model) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The model's event-time symbols as MANTRA's literal `time` leaf (issue #303): the dataset's
    independent-variable column (NONMEM's `TIME`) and the ODE system's `t`, in the unit the dataset
    declares for that column. A time read without a declared unit is refused, never assumed."""
    names: list[str] = []
    unit = None
    datainfo = getattr(model, "datainfo", None)
    if datainfo is not None:
        try:
            column = datainfo.idv_column
        except (IndexError, KeyError, ValueError):
            column = None
        if column is not None:
            names.append(column.name)
            unit = column.variable.properties.get("unit")
    ode = getattr(model.statements, "ode_system", None)
    if ode is not None and getattr(ode, "t", None) is not None:
        names.append(str(ode.t))
    if unit is None or str(unit) in ("", "1"):
        refusal = (
            "the model reads the event time, but the dataset declares no unit for its time "
            "column; MANTRA's `time` leaf needs one (issue #303)"
        )
        return {}, {name: refusal for name in names}
    leaf = {"op": "time", "unit": {"symbol": str(unit)}}
    return {name: dict(leaf) for name in names}, {}


def _omega_leaf(block: str, row: str, col: str) -> dict[str, str]:
    """The `omega` leaf (variance form) for the PharmPy covariance parameter of one IIV cell."""
    return {"op": "omega", "block": block, "row": row, "col": col, "form": "variance"}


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

    # A `str` kind, or a complete `omega`/`sigma` leaf template for a symbol that reads the model's
    # own variability (issue #97); see `sympy_to_mantra_ast`.
    symbol_types: dict[str, Any] = {}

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
                fixed_here: list[tuple[str, str]] = []
                symbol_types[eff_name] = "random_effect"
                var_expr = dist.variance
                # Get numerical variance
                cov_val = 0.1
                block_id = f"IIV_{eff_name}" if len(iiv) > 1 else "IIV"
                if hasattr(var_expr, "name") and var_expr.name in model.parameters:
                    cov_val = float(model.parameters[var_expr.name].init)
                    iiv_param_names.add(var_expr.name)
                    if model.parameters[var_expr.name].fix:
                        fixed_here.append((eff_name, eff_name))
                    # A statement that reads this variance parameter reads the covariance cell.
                    symbol_types[var_expr.name] = _omega_leaf(block_id, eff_name, eff_name)
                elif isinstance(var_expr, (int, float)):
                    cov_val = float(var_expr)

                re_blocks.append(
                    RandomEffectBlockIR(
                        id=block_id,
                        effects=[eff_name],
                        covariance=[[cov_val]],
                        fixed_covariances=fixed_here,
                    )
                )
                source_map["random_effects"][eff_name] = eff_name
            elif isinstance(dist, JointNormalDistribution):
                effects = list(dist.names)
                for eff in effects:
                    symbol_types[eff] = "random_effect"
                    source_map["random_effects"][eff] = eff

                cov_mat: list[list[float]] = []
                fixed_here = []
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
                            if model.parameters[elem_sympy.name].fix and r <= c:
                                fixed_here.append((effects[r], effects[c]))
                            symbol_types.setdefault(
                                elem_sympy.name,
                                _omega_leaf(
                                    f"IIV_{idx+1}" if len(iiv) > 1 else "IIV",
                                    effects[r],
                                    effects[c],
                                ),
                            )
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
                        fixed_covariances=fixed_here,
                    )
                )

    # Issue #34: several independent PharmPy distributions are one MANTRA block whose declared
    # block-diagonal structure has a group per distribution: the cross-distribution covariances
    # are structural zeros in both, and MANTRA has exactly one subject-level block.
    if len(re_blocks) > 1:
        effects_all = [eff for block in re_blocks for eff in block.effects]
        n_all = len(effects_all)
        merged = [[0.0] * n_all for _ in range(n_all)]
        offset = 0
        for block in re_blocks:
            size = len(block.effects)
            for r in range(size):
                for c in range(size):
                    merged[offset + r][offset + c] = block.covariance[r][c]
            offset += size
        for kind in symbol_types.values():
            if isinstance(kind, dict) and kind.get("op") == "omega":
                kind["block"] = "IIV"
        re_blocks = [
            RandomEffectBlockIR(
                id="IIV",
                effects=effects_all,
                covariance=merged,
                structure=[list(block.effects) for block in re_blocks],
                fixed_covariances=[pair for block in re_blocks for pair in block.fixed_covariances],
            )
        ]

    # 2. Identify statements: individual parameters vs ODEs vs outputs
    indiv_params: list[IndividualParameterIR] = []
    cs_statement = None
    y_assignment = None
    ipred_assignment = None
    # Every dependent variable's assignment, keyed by symbol name (issue #46): a multi-endpoint
    # PharmPy model has one `Y_k` per DVID, and each carries its own residual parameters.
    dependent_names = {str(symbol) for symbol in model.dependent_variables}
    dependent_assignments: dict[str, Any] = {}

    for s in model.statements:
        if hasattr(s, "ode_system") or s.__class__.__name__ == "CompartmentalSystem":
            cs_statement = s
        elif hasattr(s, "symbol"):
            if s.symbol.name in dependent_names:
                dependent_assignments[s.symbol.name] = s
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
    residual_parameter_ids: set[str] = set()
    # Identify residual parameters from Y assignment if possible
    residual_param_names: set[str] = set()
    for assignment in dependent_assignments.values() or ([y_assignment] if y_assignment else []):
        y_expr = assignment.expression._sympy_() if hasattr(assignment.expression, "_sympy_") else assignment.expression
        for free_symb in y_expr.free_symbols:
            if free_symb.name in model.parameters and not free_symb.name.startswith(("IPRED", "Y")):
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
        if role == "residual":
            residual_parameter_ids.add(p.name)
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
        if p.fix:
            # Issue #199: an honest certificate entry, replacing the previous silent omission —
            # a fixed PharmPy parameter is carried forward exactly, as a companion
            # `HeldParameterRequest` document (`held_parameter_request_from_ir`, below), not
            # dropped.
            certificate_entries.append(
                {
                    "construct": f"parameters.{p.name}.fix",
                    "class": "exact",
                    "explanation": "PharmPy Parameter(fix=True) carried forward as a companion held-parameter request (issue #199)",
                }
            )

    # Now convert individual parameter assignments. Output symbols (`Y`/`IPRED`, and every further
    # dependent variable's `Y_k`/`IPRED_k`, issue #46) are endpoints, not individual parameters.
    output_names = {"Y", "IPRED", "PRED"} | dependent_names
    output_names |= {f"IPRED_{k}" for k in range(2, len(dependent_names) + 1)}
    time_symbols, time_refusals = _time_symbols(model)
    for s in model.statements:
        if hasattr(s, "symbol") and s.symbol.name not in output_names and hasattr(s, "expression") and s != cs_statement:
            ip_id = s.symbol.name
            # A residual parameter read outside the endpoint's likelihood is a `sigma` leaf: as a
            # plain `fixed` read it would compile, but be treated as a constant by every
            # derivative (issue #97).
            ast_expr = sympy_to_mantra_ast(
                s.expression,
                KnownSymbols(
                    {
                        **time_symbols,
                        **symbol_types,
                        **{
                            name: {"op": "sigma", "id": name, "form": "scale"}
                            for name in residual_parameter_ids
                        },
                    },
                    time_refusals,
                ),
            )
            if any(name in time_symbols for name in (str(x) for x in s.expression.free_symbols)):
                certificate_entries.append(
                    {
                        "construct": f"statements.{ip_id}.time",
                        "class": "exact",
                        "explanation": "the dataset's time column and the ODE time read as "
                        "MANTRA's literal event time, in the unit the dataset declares (issue #303)",
                    }
                )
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
                unit=e.get("unit"),
            )
            for e in mantra_meta["endpoints"]
        ]

    if len(model.dependent_variables) > 1:
        endpoints = _verified_multi_endpoint_list(
            model, endpoints, mantra_meta, dependent_assignments, parameters, certificate_entries
        )

    mantra_ir = MantraModelIR(
        id=model.name or "reconstructed_model",
        schema_version=target_schema,
        parameters=parameters,
        random_effects=re_blocks,
        individual_parameters=indiv_params,
        components=components,
        endpoints=endpoints,
        capability_requirements=cap_reqs,
        unit_definitions=mantra_meta.get("unit_definitions"),
    )

    # PharmPy carries no units, so a model that did not come through `to_pharmpy` has none. Each
    # missing unit is reported as unsupported in the certificate; none is assumed (issue #71).
    missing_units: list[str] = []
    package = dump_mantra_ir(mantra_ir, target_schema=target_schema, missing_units=missing_units)
    for construct in missing_units:
        certificate_entries.append(units.classify(construct, None, None))
    # Issue #199: `dump_mantra_ir` never writes `fix` into the package itself (MANTRA's
    # `PopulationParameter` has no such field — holding lives outside `ScientificModel` entirely,
    # as a sidecar analysis-request artifact). A fixed PharmPy parameter's status is carried here
    # instead, as a companion `HeldParameterRequest`-shaped document — `None` when nothing is
    # fixed, so a model with no held parameters round-trips with no companion document at all.
    held_request = held_parameter_request_from_ir(mantra_ir)

    certificate = {
        "adapter": "mantra-pharmpy",
        "adapter_version": "0.2.0",
        "accepted": all(
            entry["class"] in ("exact", "equivalent_rewrite")
            or entry["class"] in units.ACCEPTED_UNIT_CLASSES
            for entry in certificate_entries
        ),
        "entries": certificate_entries,
        "source_map": source_map,
        "held_parameter_request": held_request,
    }

    return package, certificate


def _likelihood_parameter_names(likelihood: LikelihoodIR) -> set[str]:
    """The residual parameter ids a likelihood references (`sigma`, `sigma_add`, `sigma_prop`, ...)."""
    return {
        value
        for key, value in likelihood.properties.items()
        if key.startswith("sigma") and isinstance(value, str)
    }


def _verified_multi_endpoint_list(
    model: Model,
    endpoints: list[EndpointIR],
    mantra_meta: dict[str, Any],
    dependent_assignments: dict[str, Any],
    parameters: list[ParameterIR],
    certificate_entries: list[dict[str, str]],
) -> list[EndpointIR]:
    """Endpoints of a multi-DV PharmPy model, checked against the model itself.

    A PharmPy model with several dependent variables is never read as a single endpoint. The
    endpoint list comes from the MANTRA metadata block (PharmPy carries no MANTRA endpoint ids or
    prediction kinds), and it is verified independently against the PharmPy statements: the
    metadata must declare one endpoint per DVID, and dependent variable `k` must reference exactly
    the residual parameters endpoint `k` declares and none of another endpoint's. Anything else is
    an unsupported (not silently guessed) translation.
    """

    def unsupported(explanation: str) -> ValueError:
        certificate_entries.append(
            {"construct": "endpoints.dvid", "class": "unsupported", "explanation": explanation}
        )
        return ValueError(explanation)

    dvids = sorted(model.dependent_variables.items(), key=lambda item: item[1])
    if "endpoints" not in mantra_meta:
        raise unsupported(
            f"PharmPy model declares {len(dvids)} dependent variables but carries no MANTRA "
            "endpoint metadata; a multi-DV model is not read as a single endpoint"
        )
    if len(endpoints) != len(dvids):
        raise unsupported(
            f"MANTRA metadata declares {len(endpoints)} endpoints for {len(dvids)} dependent variables"
        )
    if [dvid for _, dvid in dvids] != list(range(1, len(dvids) + 1)):
        raise unsupported(f"dependent-variable DVIDs {[d for _, d in dvids]} are not 1..{len(dvids)}")
    residual_owner: dict[str, str] = {}
    for endpoint in endpoints:
        for name in _likelihood_parameter_names(endpoint.likelihood):
            if name in residual_owner:
                raise unsupported(f"residual parameter {name} is shared by endpoints {residual_owner[name]} and {endpoint.id}")
            residual_owner[name] = endpoint.id
    parameter_ids = {p.id for p in parameters}
    for (symbol, dvid), endpoint in zip(dvids, endpoints):
        assignment = dependent_assignments.get(str(symbol))
        if assignment is None:
            raise unsupported(f"dependent variable {symbol} (DVID {dvid}) has no assignment")
        expression = assignment.expression
        expression = expression._sympy_() if hasattr(expression, "_sympy_") else expression
        referenced = {free.name for free in expression.free_symbols} & set(residual_owner)
        declared = _likelihood_parameter_names(endpoint.likelihood)
        if not declared <= parameter_ids:
            raise unsupported(
                f"endpoint {endpoint.id} references residual parameters {sorted(declared - parameter_ids)} "
                "that are not model parameters"
            )
        if referenced != declared:
            raise unsupported(
                f"dependent variable {symbol} (DVID {dvid}) uses residual parameters "
                f"{sorted(referenced)} but endpoint {endpoint.id} declares {sorted(declared)}"
            )
        certificate_entries.append(
            {
                "construct": f"endpoint.{endpoint.id}.dvid",
                "class": "exact",
                "explanation": f"{symbol} (DVID {dvid}) verified against endpoint {endpoint.id}'s residual parameters",
            }
        )
    return endpoints
