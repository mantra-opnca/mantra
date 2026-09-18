"""MANTRA model intermediate representation (IR) decoupled from wire schemas.

v1alpha2 and other wire schemas are transient alpha formats. This IR provides
a stable domain representation of MANTRA models that isolates translation logic
from future wire schema migrations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParameterIR:
    id: str
    value: float
    unit: str | None = None
    domain: str = "positive"
    role: str = "structural"
    lower: float | None = None
    upper: float | None = None
    fix: bool = False


@dataclass
class RandomEffectBlockIR:
    id: str
    effects: list[str]
    covariance: list[list[float]]
    # Retained verbatim so an occasion-level (IOV) block is never silently read as IIV.
    level: Any = None


@dataclass
class IndividualParameterIR:
    id: str
    unit: str | None
    expression: dict[str, Any]


@dataclass
class PeripheralCompartmentIR:
    clearance: str
    volume: str


@dataclass
class DepotCompartmentIR:
    id: str
    absorption_rate: str
    fraction: float = 1.0


@dataclass
class ComponentIR:
    kind: str
    id: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class LikelihoodIR:
    kind: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class EndpointIR:
    id: str
    component: str
    prediction: str | dict[str, Any]
    likelihood: LikelihoodIR


@dataclass
class MantraModelIR:
    id: str
    schema_version: str
    parameters: list[ParameterIR] = field(default_factory=list)
    random_effects: list[RandomEffectBlockIR] = field(default_factory=list)
    individual_parameters: list[IndividualParameterIR] = field(default_factory=list)
    components: list[ComponentIR] = field(default_factory=list)
    endpoints: list[EndpointIR] = field(default_factory=list)
    capability_requirements: list[str] = field(default_factory=list)
    data_bindings: list[Any] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)


def load_mantra_ir(package: dict[str, Any]) -> MantraModelIR:
    """Normalize a MANTRA package dictionary into a decoupled MantraModelIR."""
    schema_version = package.get("schema_version", "")
    if not (schema_version.startswith("mantra.model-package/") or schema_version == ""):
        raise ValueError(f"unsupported model package schema: {schema_version}")

    scientific_model = package.get("scientific_model", {})
    model_id = scientific_model.get("id", "model")

    # Parameters
    parameters: list[ParameterIR] = []
    for p in scientific_model.get("parameters", []):
        unit_val = None
        if isinstance(p.get("unit"), dict):
            unit_val = p["unit"].get("symbol")
        elif isinstance(p.get("unit"), str):
            unit_val = p["unit"]

        domain_val = p.get("domain", "positive")
        lower = p.get("lower")
        upper = p.get("upper")
        # Object-valued domains carry their own bounds on the wire (`{"bounded": {...}}`,
        # `{"greater_than": {...}}`); flatten them into the IR's name + lower/upper fields so
        # `dump_mantra_ir` can rebuild them instead of coercing them to "positive".
        if isinstance(domain_val, dict):
            ((domain_name, bounds),) = domain_val.items()
            domain_val = domain_name
            lower = bounds.get("lower")
            upper = bounds.get("upper")

        parameters.append(
            ParameterIR(
                id=p["id"],
                value=float(p["value"]),
                unit=unit_val,
                domain=domain_val,
                role=p.get("role", "structural"),
                lower=lower,
                upper=upper,
                fix=bool(p.get("fix", False)),
            )
        )

    # Random effects
    random_effects: list[RandomEffectBlockIR] = []
    for re in scientific_model.get("random_effects", []):
        random_effects.append(
            RandomEffectBlockIR(
                id=re["id"],
                effects=list(re.get("effects", [])),
                covariance=[[float(x) for x in row] for row in re.get("covariance", [])],
                level=re.get("level"),
            )
        )

    # Individual parameters
    individual_parameters: list[IndividualParameterIR] = []
    for ip in scientific_model.get("individual_parameters", []):
        unit_val = None
        if isinstance(ip.get("unit"), dict):
            unit_val = ip["unit"].get("symbol")
        elif isinstance(ip.get("unit"), str):
            unit_val = ip["unit"]

        individual_parameters.append(
            IndividualParameterIR(
                id=ip["id"],
                unit=unit_val,
                expression=dict(ip.get("expression", {})),
            )
        )

    # Components
    components: list[ComponentIR] = []
    for comp in scientific_model.get("components", []):
        kind = comp.get("kind", "")
        cid = comp.get("id", "")
        props = {k: v for k, v in comp.items() if k not in ("kind", "id")}
        components.append(ComponentIR(kind=kind, id=cid, properties=props))

    # Endpoints
    endpoints: list[EndpointIR] = []
    for ep in scientific_model.get("endpoints", []):
        eid = ep.get("id", "")
        cid = ep.get("component", "")
        pred = ep.get("prediction", "central_concentration")
        lh_dict = ep.get("likelihood", {})
        lh_kind = lh_dict.get("kind", "combined_normal")
        lh_props = {k: v for k, v in lh_dict.items() if k != "kind"}
        endpoints.append(
            EndpointIR(
                id=eid,
                component=cid,
                prediction=pred,
                likelihood=LikelihoodIR(kind=lh_kind, properties=lh_props),
            )
        )

    return MantraModelIR(
        id=model_id,
        schema_version=schema_version or "mantra.model-package/v1alpha5",
        parameters=parameters,
        random_effects=random_effects,
        individual_parameters=individual_parameters,
        components=components,
        endpoints=endpoints,
        capability_requirements=list(package.get("capability_requirements", [])),
        data_bindings=list(package.get("data_bindings", [])),
        extensions=dict(package.get("extensions", {})),
    )


def dump_mantra_ir(
    ir: MantraModelIR, target_schema: str = "mantra.model-package/v1alpha5"
) -> dict[str, Any]:
    """Serialize MantraModelIR to a wire-format dictionary according to the target schema."""
    parameters: list[dict[str, Any]] = []
    for p in ir.parameters:
        domain_val: Any = p.domain
        if p.lower is not None and p.upper is not None:
            domain_val = {"bounded": {"lower": p.lower, "upper": p.upper}}
        elif p.domain == "greater_than" and p.lower is not None:
            domain_val = {"greater_than": {"lower": p.lower}}
        elif p.domain not in ("positive", "nonnegative", "real"):
            domain_val = "positive"

        p_dict: dict[str, Any] = {
            "id": p.id,
            "value": p.value,
            "unit": {"symbol": p.unit or "1"},
            "domain": domain_val,
            "role": p.role,
        }
        parameters.append(p_dict)

    random_effects: list[dict[str, Any]] = []
    for re in ir.random_effects:
        block: dict[str, Any] = {
            "id": re.id,
            "effects": re.effects,
            "covariance": re.covariance,
        }
        if re.level is not None:
            block["level"] = re.level
        random_effects.append(block)

    individual_parameters: list[dict[str, Any]] = []
    for ip in ir.individual_parameters:
        ip_dict: dict[str, Any] = {
            "id": ip.id,
            "expression": ip.expression,
        }
        ip_dict["unit"] = {"symbol": ip.unit or "1"}
        individual_parameters.append(ip_dict)

    components: list[dict[str, Any]] = []
    for comp in ir.components:
        comp_dict: dict[str, Any] = {
            "kind": comp.kind,
            "id": comp.id,
            **comp.properties,
        }
        components.append(comp_dict)

    endpoints: list[dict[str, Any]] = []
    for ep in ir.endpoints:
        lh_dict = {"kind": ep.likelihood.kind, **ep.likelihood.properties}
        endpoints.append(
            {
                "id": ep.id,
                "component": ep.component,
                "prediction": ep.prediction,
                "likelihood": lh_dict,
            }
        )

    return {
        "schema_version": target_schema,
        "scientific_model": {
            "id": ir.id,
            "parameters": parameters,
            "random_effects": random_effects,
            "individual_parameters": individual_parameters,
            "components": components,
            "endpoints": endpoints,
        },
        "data_bindings": ir.data_bindings,
        "capability_requirements": ir.capability_requirements,
        "extensions": ir.extensions,
    }
