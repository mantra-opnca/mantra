import json
from pathlib import Path

from mantra_pharmpy import canonical_bytes, canonical_hash, export_envelope, import_envelope


def test_bounded_package_round_trip_is_accepted():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    envelope = export_envelope(package)
    rebuilt, certificate = import_envelope(envelope)
    assert rebuilt == package
    assert certificate["accepted"] is True
    assert envelope["execution_evidence"] == "semantic_round_trip_only"


def test_unsupported_route_stops_translation(monkeypatch):
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    package["scientific_model"]["components"][0]["administration"] = "two_compartment_magic"
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported translation was silently accepted")


def test_rfc8785_shared_golden_vector():
    root = Path(__file__).parents[3]
    vector = json.loads((root / "fixtures" / "canonical-json.golden.json").read_text())
    assert canonical_bytes(vector["input"]).decode() == vector["canonical"]
    assert canonical_hash(vector["input"]) == vector["sha256"]


def test_unsupported_expression_stops_translation():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    package["scientific_model"]["individual_parameters"][0]["expression"] = {
        "op": "constant",
        "value": 4.0,
    }
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported expression was silently accepted")
