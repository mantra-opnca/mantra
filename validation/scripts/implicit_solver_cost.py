#!/usr/bin/env python3
"""What the implicit side of an ODE fit costs under its declared alternatives (issue #476, slice 3).

Two questions, one thread, the arms alternating:

- the stiff models of `per_fit_go_rule.json` fitted with today's defaults and with `rodas4_jet` at
  every derivative order, whose exact higher orders come from the factored joint pass;
- two published reaction networks of the PEtab collection (fetched at `petab_collection.py`'s pinned
  commit and digest, never committed), a few iterations of `mantra qsp fit` with dense or sparse LU
  and with forward sensitivities or the checkpointed adjoint.

It answers what is worth declaring and decides no default. A failure is a row.
`render_implicit_solver_cost.py` writes the page from the report. `--part networks` runs the second
question alone and puts it in the committed report beside the stiff rows, with its own commit.

    uv run python3 validation/scripts/implicit_solver_cost.py --mode smoke|full [--part networks] [ROOT]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capped_run  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import per_fit_solver  # noqa: E402
import petab_collection as collection  # noqa: E402
import petab_v1  # noqa: E402

LAYER, STEM = "validation/ode_solver_cost", "implicit_solver_cost"
ORDERS = ("value-only", "first-order", "second-order", "higher-order")
STIFF_ARMS = {
    "today": [],
    "rodas4_jet": [f for order in ORDERS for f in (f"--generic-ode-solver-{order}", "rodas4_jet")],
}
NETWORK_ARMS = {
    f"{linear}, {name}": ["--generic-ode-linear-solver", linear, "--ode-gradient", gradient]
    for name, gradient in (("forward", "forward"), ("adjoint", "checkpointed_adjoint"))
    for linear in ("dense", "sparse")
}
NETWORKS = {"smoke": ["Boehm_JProteomeRes2014"],
            "full": ["Lucarelli_CellSystems2018", "SalazarCavazos_MBoC2020"]}
ITERATIONS = 2
LIMIT_S = {"smoke": 150, "full": 300}
LIMIT_GIB = 8
REPEATS = {"smoke": 1, "full": 3}
# An arm this slow is far outside the noise a repeat would show.
ONCE_ABOVE_S = 60


def timed(command, limit):
    """`(result, seconds, failure)` of one run."""
    began = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "out.json"
        try:
            done, _ = capped_run.run([*command, "--threads", "1", "--output", str(path)],
                                     limit=limit, gib=LIMIT_GIB)
        except subprocess.TimeoutExpired:
            return None, float(limit), f"no result within {limit} s"
        except capped_run.OverMemory as stopped:
            return None, time.monotonic() - began, str(stopped)
        took = time.monotonic() - began
        if not path.exists():
            lines = [x for x in done.stderr.splitlines() if x.strip()]
            return None, took, (lines[-1] if lines else f"exit {done.returncode}")[:300]
        return json.loads(path.read_text()), took, None


def alternate(arms, command, read, mode):
    """Every arm once a round, a failed arm not run again."""
    rows = {name: {"seconds": []} for name in arms}
    for _ in range(REPEATS[mode]):
        for name, flags in arms.items():
            row = rows[name]
            if "failure" in row or max(row["seconds"], default=0) > ONCE_ABOVE_S:
                continue
            result, took, why = timed([*command, *flags], LIMIT_S[mode])
            row["seconds"].append(took)
            if why:
                row["failure"] = why
            else:
                row.update(read(result))
    return rows


def of_fit(result):
    return {"objective": result["objective"], "iterations": len(result["iterations"]),
            "converged": result["converged"]}


def of_network(result):
    if result.get("total") is None:
        why = [f["reason"] for f in result.get("failures", [])]
        return {"failure": (why or ["no total"])[0]}
    return {"objective": result["total"]}


def stiff(root, binary, folder, mode):
    rule = json.loads((root / LAYER / "per_fit_go_rule.json").read_text())
    built = per_fit_solver.inputs(root, binary, folder)
    names = ["stiff_binding"] if mode == "smoke" else list(rule["stiff"])
    out = []
    for name in names:
        model, events, *extra = built[name]
        for optimizer in rule["optimizers"]:
            command = [binary, "fit", str(model), str(events), "--optimizer", optimizer,
                       "--max-iterations", str(rule["max_iterations"]), "--no-uncertainty",
                       *(extra[0] if extra else [])]
            out.append({"case": name, "optimizer": optimizer,
                        "arms": alternate(STIFF_ARMS, command, of_fit, mode)})
            print(json.dumps(out[-1]), file=sys.stderr, flush=True)
    return out


def networks(binary, folder, mode):
    archive = folder / "collection"
    archive.mkdir()
    collection.unpack(collection.download(collection.ARCHIVE, collection.ARCHIVE_SHA256), archive)
    out = []
    for name in NETWORKS[mode]:
        folders = sorted(archive.glob(f"*/problems/{name}/v1"))
        problem = folders[0] / f"{name}.yaml"
        if not problem.exists():
            problem = sorted(folders[0].glob("*.yaml"))[0]
        converted, _ = petab_v1.write(problem, folder / name / "v2")
        inputs = folder / name / "in"
        code, why, _ = collection.run([binary, "exchange", "petab-import", str(converted), "--output-dir",
                                       str(inputs), "--allow-lossy", "--time-unit", "s"])
        if code:
            out.append({"case": name, "failure": why})
            continue
        request = json.loads((inputs / "request.json").read_text())
        request["max_iterations"] = ITERATIONS
        request.pop("trust_region_step", None)
        # The adjoint gives a gradient and no curvature: `rtr` refuses it and `lbfgs` takes it.
        request["optimizer"] = "lbfgs"
        (inputs / "request.json").write_bytes(json.dumps(request).encode())
        model = json.loads((inputs / "model.json").read_text())["scientific_model"]
        estimated = len(model["parameters"]) - len(request.get("held", {}).get("held", []))
        ode = next(c for c in model["components"] if c["kind"] == "generic_ode")
        command = [binary, "qsp", "fit", *(str(inputs / n) for n in (
            "model.json", "protocol.json", "measurements.json", "request.json")), "--no-uncertainty"]
        out.append({"case": name, "states": len(ode["compartments"]), "estimated": estimated,
                    "arms": alternate(NETWORK_ARMS, command, of_network, mode)})
        print(json.dumps(out[-1]), file=sys.stderr, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--part", choices=("all", "networks"), default="all")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary, began = str(root / "target/release/mantra"), time.monotonic()
    path = evidence_tier.report_path(root / LAYER / "reports", STEM, args.mode)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        if args.part == "networks":
            report = json.loads(path.read_text())
            report["networks"] = networks(binary, folder, args.mode)
            report["networks_run"] = evidence_provenance.stamp(
                {"total_seconds": time.monotonic() - began}, root)
            path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
            return
        report = {"schema": "mantra.implicit-solver-cost/v1alpha1", "issue": 476, "mode": args.mode,
                  "stiff": stiff(root, binary, folder, args.mode),
                  "networks": networks(binary, folder, args.mode)}
    report["total_seconds"] = time.monotonic() - began
    evidence_provenance.stamp(report, root)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
