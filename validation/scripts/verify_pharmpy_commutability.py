#!/usr/bin/env python3
"""Cross-runtime commutability verification between MANTRA and PharmPy."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

# Add adapters/pharmpy/src to path
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "adapters" / "pharmpy" / "src"))

from mantra_pharmpy import (
    canonical_hash,
    compare_predictions,
    compute_prediction_fingerprint,
    evaluate_pharmpy_predictions,
    from_pharmpy,
    to_pharmpy,
)


def verify_fixture(pkg_name: str, events_name: str | None = None) -> dict[str, Any]:
    pkg_path = repo_root / "fixtures" / pkg_name
    pkg = json.loads(pkg_path.read_text())
    h_orig = canonical_hash(pkg["scientific_model"])

    # 1. Translate to PharmPy Model
    model, cert = to_pharmpy(pkg)
    if not cert["accepted"]:
        return {
            "fixture": pkg_name,
            "status": "failed",
            "reason": "to_pharmpy translation rejected",
        }

    # 2. Reconstruct from PharmPy Model
    reconstructed, recon_cert = from_pharmpy(model)
    h_recon = canonical_hash(reconstructed["scientific_model"])
    fixed_point = h_orig == h_recon

    # 3. Cross-runtime prediction comparison if events available with single dose
    pred_check = None
    if events_name:
        events_path = repo_root / "fixtures" / events_name
        events_data = json.loads(events_path.read_text())
        dose_records = [
            r
            for r in events_data.get("records", [])
            if r.get("kind") in ("dose", "bolus_dose", "extravascular_dose")
        ]
        # Compare against MANTRA simulation for fixtures with single dose at t=0
        if len(dose_records) >= 1 and all(r.get("time") == 0.0 for r in dose_records):
            # The prebuilt binary where it exists, never `cargo run` inside the validation
            # graph: re-uplifting `target/release/mantra` removes it while another node runs it.
            prebuilt = repo_root / "target" / "release" / "mantra"
            mantra_cli = (
                [str(prebuilt)]
                if prebuilt.exists()
                else [sys.executable, str(repo_root / "validation/scripts/release.py"), "run", "-p", "mantra-cli",
                      "--bin", "mantra", "--"]
            )
            sim_res = subprocess.run(
                [
                    *mantra_cli,
                    "simulate",
                    str(pkg_path),
                    str(events_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            sim_data = json.loads(sim_res.stdout)
            obs_records = [r for r in sim_data if r.get("record_state") == "observed"]
            if obs_records:
                first_subject = obs_records[0]["subject"]
                sub_records = [r for r in obs_records if r["subject"] == first_subject]
                mantra_preds = [r["prediction"] for r in sub_records]
                times = [r["time"] for r in sub_records]
                dose = float(dose_records[0].get("amount", 100.0))

                pharmpy_preds = evaluate_pharmpy_predictions(model, times, dose=dose)
                pred_check = compare_predictions(mantra_preds, pharmpy_preds, atol=1e-5, rtol=1e-5)

    fp = compute_prediction_fingerprint(model, times=[0.5, 1.0, 2.0, 4.0, 8.0], dose=100.0)

    return {
        "fixture": pkg_name,
        "status": "passed",
        "fixed_point_verified": fixed_point,
        "source_hash": h_orig,
        "reconstructed_hash": h_recon,
        "prediction_check": pred_check,
        "prediction_fingerprint": fp["fingerprint"],
        "certificate_entries_count": len(cert["entries"]),
    }


def main() -> None:
    fixtures = [
        ("one_compartment_oral.model.json", "one_compartment_oral.events.json"),
        ("mammillary_two_compartment.model.json", "mammillary_two_compartment.events.json"),
        ("mammillary_three_compartment.model.json", "mammillary_three_compartment.events.json"),
        ("mammillary_four_compartment_extravascular.model.json", "mammillary_four_compartment_extravascular.events.json"),
        ("two_compartment_iv_bolus.model.json", "two_compartment_iv_bolus.events.json"),
        ("one_compartment_iv_bolus_michaelis_menten.model.json", "one_compartment_iv_bolus_michaelis_menten.events.json"),
    ]

    results = []
    all_passed = True
    for pkg_name, events_name in fixtures:
        print(f"Verifying {pkg_name}...")
        res = verify_fixture(pkg_name, events_name)
        results.append(res)
        print(f"  Status: {res['status']}, Fixed point: {res.get('fixed_point_verified')}")
        if res.get("prediction_check"):
            print(f"  Prediction check: {res['prediction_check']['passed']} (max abs diff: {res['prediction_check']['max_abs_diff']:.2e})")
            if not res["prediction_check"]["passed"]:
                all_passed = False
        if not res.get("fixed_point_verified"):
            all_passed = False

    report = {
        "verified_fixtures": results,
        "overall_passed": all_passed,
    }

    out_dir = repo_root / "validation" / "commutability" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "commutability_report.json"
    out_file.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"\nCommutability report written to {out_file}")

    if not all_passed:
        print("Commutability verification failed!")
        sys.exit(1)
    print("All commutability verifications passed!")


if __name__ == "__main__":
    main()
