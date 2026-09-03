"""MANTRA/PharmPy transport envelope.

The v0.1 adapter transports the exact bounded semantic subset into an inspectable
envelope and validates that PharmPy is available. It does not claim that an external
estimator executed the model; that evidence class remains a later release gate.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import rfc8785

SCHEMA = "mantra.pharmpy-envelope/v1alpha1"
MODEL_SCHEMA = "mantra.model-package/v1alpha2"
SUPPORTED_ROUTES = {"iv_bolus", "infusion", "extravascular_first_order"}
SUPPORTED_ERRORS = {
    "additive_normal",
    "proportional_normal",
    "combined_normal",
    "log_normal",
}


def _is_log_normal_individual(expression: dict[str, Any]) -> bool:
    if expression.get("op") != "multiply" or len(expression.get("args", [])) != 2:
        return False
    fixed, exponential = expression["args"]
    return (
        fixed.get("op") == "fixed"
        and exponential.get("op") == "exp"
        and exponential.get("arg", {}).get("op") == "random_effect"
    )


def canonical_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def canonical_bytes(value: dict[str, Any]) -> bytes:
    """Serialize a JSON-compatible value according to RFC 8785 (JCS)."""
    return rfc8785.dumps(value)


def _entries(package: dict[str, Any]) -> list[dict[str, str]]:
    model = package["scientific_model"]
    components = model.get("components", [])
    endpoints = model.get("endpoints", [])
    component = components[0] if len(components) == 1 else {}
    endpoint = endpoints[0] if len(endpoints) == 1 else {}
    route = component.get("administration", "unsupported")
    error = endpoint.get("likelihood", {}).get("kind", "unsupported")
    supported_structure = component.get("kind") == "one_compartment_linear"
    supported_individuals = all(
        _is_log_normal_individual(parameter.get("expression", {}))
        for parameter in model.get("individual_parameters", [])
    )
    entries = [
        {
            "construct": "one_compartment_linear_pk",
            "class": "exact" if supported_structure and len(endpoints) == 1 else "unsupported",
            "explanation": "bounded MANTRA/PharmPy structural subset",
        },
        {
            "construct": "individual_parameter_expressions",
            "class": "equivalent_rewrite" if supported_individuals else "unsupported",
            "explanation": "bounded fixed-effect times exp(random-effect) mapping",
        },
        {
            "construct": f"route.{route}",
            "class": "exact" if route in SUPPORTED_ROUTES else "unsupported",
            "explanation": "route capability negotiation",
        },
        {
            "construct": f"residual.{error}",
            "class": "exact" if error in SUPPORTED_ERRORS else "unsupported",
            "explanation": "continuous residual capability negotiation",
        },
        {
            "construct": "iiv.lognormal_dense_omega",
            "class": "equivalent_rewrite",
            "explanation": "MANTRA dense Omega maps to PharmPy joint-normal random variables",
        },
    ]
    return entries


def export_envelope(package: dict[str, Any]) -> dict[str, Any]:
    if package.get("schema_version") != MODEL_SCHEMA:
        raise ValueError("unsupported MANTRA model-package schema")
    entries = _entries(package)
    if any(entry["class"] == "unsupported" for entry in entries):
        raise ValueError("model contains unsupported PharmPy adapter constructs")
    try:
        import pharmpy  # type: ignore

        version = pharmpy.__version__
    except ImportError as error:  # pragma: no cover - environment diagnostic
        raise RuntimeError("PharmPy Core 2.2.0 is required for adapter execution") from error
    source_hash = canonical_hash(package)
    return {
        "schema_version": SCHEMA,
        "adapter": "mantra-pharmpy",
        "adapter_version": "0.1.0",
        "pharmpy_version": version,
        "source_hash": source_hash,
        "translation": entries,
        "scientific_model": copy.deepcopy(package),
        "execution_evidence": "semantic_round_trip_only",
    }


def import_envelope(envelope: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if envelope.get("schema_version") != SCHEMA:
        raise ValueError("unsupported PharmPy envelope schema")
    package = copy.deepcopy(envelope["scientific_model"])
    destination_hash = canonical_hash(package)
    certificate = {
        "adapter": envelope["adapter"],
        "adapter_version": envelope["adapter_version"],
        "source_hash": envelope["source_hash"],
        "destination_hash": destination_hash,
        "entries": envelope["translation"],
        "lossy_approved": False,
        "accepted": envelope["source_hash"] == destination_hash
        and all(entry["class"] in {"exact", "equivalent_rewrite"} for entry in envelope["translation"]),
    }
    return package, certificate
