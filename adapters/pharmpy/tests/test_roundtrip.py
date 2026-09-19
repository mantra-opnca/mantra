import json
import subprocess
from pathlib import Path
import pharmpy.model as pmm

from mantra_pharmpy import (
    canonical_bytes,
    canonical_hash,
    compare_predictions,
    compute_prediction_fingerprint,
    evaluate_pharmpy_predictions,
    export_envelope,
    from_pharmpy,
    import_envelope,
    to_pharmpy,
)


def test_bounded_package_round_trip_is_accepted():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    envelope = export_envelope(package)
    rebuilt, certificate = import_envelope(envelope)
    assert rebuilt["scientific_model"] == package["scientific_model"]
    assert certificate["accepted"] is True
    assert envelope["execution_evidence"] == "real_model_object_constructed"
    assert "source_map" in envelope


def test_object_valued_domains_round_trip_through_the_ir():
    from mantra_pharmpy.ir import dump_mantra_ir, load_mantra_ir

    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    parameters = package["scientific_model"]["parameters"]
    parameters[1]["domain"] = {"greater_than": {"lower": 5.0}}
    parameters[2]["domain"] = {"bounded": {"lower": 0.01, "upper": 10.0}}
    rebuilt = dump_mantra_ir(load_mantra_ir(package))
    assert rebuilt["scientific_model"]["parameters"] == parameters


def test_to_pharmpy_builds_real_model_object():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    model, cert = to_pharmpy(package)
    assert isinstance(model, pmm.Model)
    assert cert["accepted"] is True
    assert model.name == "oral-one-compartment"
    assert "CL" in [p.name for p in model.parameters]
    assert "V" in [p.name for p in model.parameters]
    assert "Ka" in [p.name for p in model.parameters]
    assert "ETA_CL" in [v.name for v in model.random_variables.iiv.free_symbols]


def test_all_routes_and_mammillary_round_trip_exact_hash():
    root = Path(__file__).parents[3]
    fixtures = [
        "one_compartment_oral.model.json",
        "mammillary_two_compartment.model.json",
        "mammillary_three_compartment.model.json",
        "mammillary_four_compartment_extravascular.model.json",
        "two_compartment_iv_bolus.model.json",
        "one_compartment_iv_bolus_michaelis_menten.model.json",
    ]

    for f_name in fixtures:
        pkg_path = root / "fixtures" / f_name
        if not pkg_path.exists():
            continue
        pkg = json.loads(pkg_path.read_text())
        h_orig = canonical_hash(pkg["scientific_model"])

        model, cert = to_pharmpy(pkg)
        assert cert["accepted"] is True
        assert isinstance(model, pmm.Model)

        reconstructed, recon_cert = from_pharmpy(model)
        assert recon_cert["accepted"] is True
        h_recon = canonical_hash(reconstructed["scientific_model"])

        assert h_orig == h_recon, f"Hash mismatch on {f_name}: orig {h_orig} vs recon {h_recon}"


def test_all_residual_error_models():
    root = Path(__file__).parents[3]
    base_pkg = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())

    for err_kind in ["additive_normal", "proportional_normal", "combined_normal", "log_normal"]:
        pkg = json.loads(json.dumps(base_pkg))
        if err_kind == "additive_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "additive_normal",
                "sigma_add": "SIGMA_ADD",
            }
        elif err_kind == "proportional_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "proportional_normal",
                "sigma_prop": "SIGMA_PROP",
            }
        elif err_kind == "log_normal":
            pkg["scientific_model"]["endpoints"][0]["likelihood"] = {
                "kind": "log_normal",
                "sigma": "SIGMA_ADD",
            }

        model, cert = to_pharmpy(pkg)
        assert cert["accepted"] is True
        assert isinstance(model, pmm.Model)

        reconstructed, _ = from_pharmpy(model)
        assert reconstructed["scientific_model"]["endpoints"][0]["likelihood"]["kind"] == err_kind


def test_cross_runtime_prediction_fingerprint_matches_mantra():
    root = Path(__file__).parents[3]
    pkg_path = root / "fixtures" / "one_compartment_oral.model.json"
    events_path = root / "fixtures" / "one_compartment_oral.events.json"

    pkg = json.loads(pkg_path.read_text())
    model, _ = to_pharmpy(pkg)

    # Run MANTRA simulation
    sim_res = subprocess.run(
        [
            "cargo",
            "run",
            "-q",
            "--release",
            "-p",
            "mantra-cli",
            "--",
            "simulate",
            str(pkg_path),
            str(events_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    mantra_sim = json.loads(sim_res.stdout)
    sub1_obs = [r for r in mantra_sim if r["record_state"] == "observed" and r["subject"] == "subject-1"]
    mantra_preds = [r["prediction"] for r in sub1_obs]
    mantra_times = [r["time"] for r in sub1_obs]

    # Evaluate with PharmPy
    pharmpy_preds = evaluate_pharmpy_predictions(model, times=mantra_times, dose=100.0)

    cmp_res = compare_predictions(mantra_preds, pharmpy_preds, atol=1e-10)
    assert cmp_res["passed"] is True, f"Prediction mismatch: max diff {cmp_res['max_abs_diff']}"
    assert cmp_res["max_abs_diff"] < 1e-12

    # Deterministic fingerprint test
    fp = compute_prediction_fingerprint(model, times=mantra_times, dose=100.0)
    assert "fingerprint" in fp
    assert len(fp["predictions"]) == len(mantra_times)


def test_unsupported_route_stops_translation():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    package["scientific_model"]["components"][0]["administration"] = "two_compartment_magic"
    try:
        export_envelope(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported translation was silently accepted")


def test_occasion_level_block_stops_export():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    package["scientific_model"]["random_effects"].append(
        {
            "id": "IOV",
            "effects": ["KAPPA_CL"],
            "covariance": [[0.05]],
            "level": {"occasion": {"trigger": {"series_change": {"series": "period"}}}},
        }
    )
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported random-effect level" in str(error)
    else:
        raise AssertionError("occasion-level block was silently exported as IIV")


def test_initial_state_stops_export():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_iv_initial_state.model.json").read_text())
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported component initial_state" in str(error)
    else:
        raise AssertionError("declared initial amounts were silently dropped on export")


def test_pharmpy_iov_stops_import():
    import pandas as pd
    import pharmpy.modeling as modeling

    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    model, _ = to_pharmpy(package)
    dataset = pd.DataFrame(
        {
            "ID": [1, 1, 1, 1],
            "TIME": [0.0, 1.0, 12.0, 13.0],
            "AMT": [100.0, 0.0, 100.0, 0.0],
            "DV": [0.0, 1.0, 0.0, 1.2],
            "OCC": [1, 1, 2, 2],
            "EVID": [1, 0, 1, 0],
            "MDV": [1, 0, 1, 0],
        }
    )
    model = modeling.add_iov(model.replace(dataset=dataset), "OCC", ["ETA_CL"])
    assert model.random_variables.iov.names
    try:
        from_pharmpy(model)
    except ValueError as error:
        assert "unsupported inter-occasion variability" in str(error)
    else:
        raise AssertionError("PharmPy IOV was silently imported")


def test_unsupported_expression_stops_translation():
    root = Path(__file__).parents[3]
    package = json.loads((root / "fixtures" / "one_compartment_oral.model.json").read_text())
    package["scientific_model"]["individual_parameters"][0]["expression"] = {
        "op": "black_box_magic",
        "value": 4.0,
    }
    try:
        to_pharmpy(package)
    except ValueError as error:
        assert "unsupported" in str(error)
    else:
        raise AssertionError("unsupported expression was silently accepted")


def test_rfc8785_shared_golden_vector():
    root = Path(__file__).parents[3]
    vector = json.loads((root / "fixtures" / "canonical-json.golden.json").read_text())
    assert canonical_bytes(vector["input"]).decode() == vector["canonical"]
    assert canonical_hash(vector["input"]) == vector["sha256"]


def test_cli_commands_and_fingerprint(tmp_path):
    root = Path(__file__).parents[3]
    model_path = root / "fixtures" / "one_compartment_oral.model.json"
    env_path = tmp_path / "envelope.json"
    rebuilt_path = tmp_path / "rebuilt.model.json"
    cert_path = tmp_path / "cert.json"

    # 1. export-envelope
    res = subprocess.run(
        ["uv", "run", "--project", str(root / "adapters" / "pharmpy"), "mantra-pharmpy", "export-envelope", str(model_path), str(env_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert env_path.exists()
    env_data = json.loads(env_path.read_text())
    assert env_data["execution_evidence"] == "real_model_object_constructed"

    # 2. import-envelope
    res = subprocess.run(
        ["uv", "run", "--project", str(root / "adapters" / "pharmpy"), "mantra-pharmpy", "import-envelope", str(env_path), str(rebuilt_path), str(cert_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert rebuilt_path.exists()
    assert cert_path.exists()
    cert_data = json.loads(cert_path.read_text())
    assert cert_data["accepted"] is True

    # 3. fingerprint
    res = subprocess.run(
        ["uv", "run", "--project", str(root / "adapters" / "pharmpy"), "mantra-pharmpy", "fingerprint", str(model_path), "--times", "0.5", "1.0", "2.0"],
        capture_output=True,
        text=True,
        check=True,
    )
    fp_data = json.loads(res.stdout)
    assert "fingerprint" in fp_data
    assert len(fp_data["predictions"]) == 3
