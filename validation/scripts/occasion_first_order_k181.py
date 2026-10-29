#!/usr/bin/env python3
"""The first-order recovery stage ahead of the K = 181 occasion fit (issue #315).

Runs `mantra fit-pipeline` on the K = 181 cohort's every-dose Ka model
(`validation/iov_fitting/fixtures/large_scale_ka_occasion_initial.model.json`, 300 subjects with
181 once-daily doses each, 184 latent coordinates per subject, data simulated with no IOV) twice:

* `staged`: `full-fisher-rao-trust-region` on `FirstOrderGaussianContinuous` (the occasion-level
  law, every kappa linearized at zero), then `rtr[occasion]` from everything it transfers;
* `staged_declared_pi`: the same, with the transfer restricted to the fixed effects, the residual
  parameters and Omega, so Pi starts the `rtr` stage at its declared value.

Each `rtr` stage is the direct fit's configuration (`validation/iov_fitting/reports/
k181_fit_summary.json`, the default occasion fitter). Writes
`validation/occasion_first_order/reports/pipeline_k181.json`, stamped with the revision as it was
when the run started (issue #279), and refuses to write it if the checked-out commit changed
during the run. The pipelines' own output stays under `target/occasion_first_order_k181/`.

    python3 validation/scripts/occasion_first_order_k181.py [ROOT]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import provenance  # noqa: E402

MODEL = "validation/iov_fitting/fixtures/large_scale_ka_occasion_initial.model.json"
EVENTS = "validation/large_scale/fixtures/sparse_multidose_study.events.json"
DIRECT = "validation/iov_fitting/reports/k181_fit_summary.json"


def request(transfer):
    laplace = {"id": "laplace", "optimizer": "rtr", "from": "fo", "config": {"max_iterations": 150}}
    if transfer:
        laplace["transfer"] = transfer
    return {
        "schema_version": "mantra.fit-pipeline-request/v1alpha1",
        "stages": [
            {"id": "fo", "optimizer": "full-fisher-rao-trust-region", "continuation": "allow_finite_seed",
             "config": {"max_iterations": 200,
                        "population_objective": {"kind": "first_order_gaussian_continuous"}}},
            laplace,
        ],
    }


def without_pi(root):
    science = json.loads((root / MODEL).read_text())["scientific_model"]
    only = [p["id"] for p in science["parameters"]]
    for block in science["random_effects"]:
        if block["id"] == "IIV":
            effects = block["effects"]
            only += [f"omega({a},{b})" for i, a in enumerate(effects) for b in effects[: i + 1]]
    return {"only": sorted(only)}


def stage(result, stage_id):
    entry = next(s for s in result["stages"] if s["stage_id"] == stage_id)
    outcome = entry["outcome"]
    if outcome["kind"] != "ran":
        return {"outcome": outcome["kind"], "detail": outcome.get("message") or outcome.get("reason")}
    header = outcome["result"]["header"]
    model = header["model"]
    blocks = {b["id"]: b["covariance"] for b in model["random_effects"]}
    out = {
        "outcome": "ran",
        "objective_name": header["objective_name"],
        "optimizer": header["optimizer"],
        "converged": header["converged"],
        "terminal_reason": header["terminal_reason"],
        "objective": header["standing"]["objective"],
        "iterations": header["cost"]["iterations"],
        "objective_evaluations": header["cost"]["objective_evaluations"],
        "gradient_evaluations": header["cost"]["gradient_evaluations"],
        "wall_seconds": header["cost"]["wall_seconds"],
        "parameters": {p["id"]: p["value"] for p in model["parameters"]},
        "omega": blocks["IIV"],
        "pi_variance": blocks["IOV"][0][0],
        "boundary_diagnostics": header["boundary_diagnostics"],
    }
    if entry.get("transfer_in"):
        out["transfer"] = {"taken": len(entry["transfer_in"]["transfer"].get("parameters", [])),
                           "continued_from_unconverged": entry["transfer_in"]["continued_from_unconverged"]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    scratch = root / "target" / "occasion_first_order_k181"
    scratch.mkdir(parents=True, exist_ok=True)
    at_start = provenance(root)
    arms = {}
    for arm, transfer in (("staged", None), ("staged_declared_pi", without_pi(root))):
        path = scratch / f"{arm}.pipeline.json"
        path.write_bytes((json.dumps(request(transfer), indent=1) + "\n").encode())
        bundle = scratch / f"{arm}.bundle"
        argv = [str(root / "target" / "release" / "mantra"), "fit-pipeline", MODEL, EVENTS, str(path),
                "--no-uncertainty", "--bundle", str(bundle), "--overwrite"]
        start = time.perf_counter()
        completed = subprocess.run(argv, cwd=root, capture_output=True, text=True)
        wall = time.perf_counter() - start
        if completed.returncode != 0:
            raise SystemExit(f"{arm} failed:\n{completed.stderr[-4000:]}")
        result = json.loads((bundle / "pipeline-result.json").read_text())
        arms[arm] = {
            "argv": [str(Path(a).relative_to(root)) if a.startswith(str(root)) else a for a in argv[1:]],
            "authoritative_stage": result.get("authoritative_stage"),
            "wall_seconds": wall,
            "first_order": stage(result, "fo"),
            "laplace": stage(result, "laplace"),
        }
        print(f"{arm}: {arms[arm]['laplace'].get('iterations')} Laplace iterations, "
              f"objective {arms[arm]['laplace'].get('objective')}, {wall / 60:.1f} min", flush=True)
    direct = json.loads((root / DIRECT).read_text())
    summary = {
        "schema": "mantra.validation.occasion-first-order-k181/v1",
        "model": MODEL,
        "events": EVENTS,
        "direct": {key: direct[key] for key in (
            "converged", "iterations", "objective", "start_objective", "counters", "wall_seconds",
            "pi_variance", "parameters", "omega", "head")},
        "arms": arms,
    }
    if provenance(root)["head"] != at_start["head"]:
        raise SystemExit("the checked-out commit changed during the run; rerun it")
    summary.update(at_start)
    out = root / "validation" / "occasion_first_order" / "reports" / "pipeline_k181.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
