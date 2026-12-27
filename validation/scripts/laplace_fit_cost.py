#!/usr/bin/env python3
"""The cost of a `LaplaceContinuous` fit on the six FeRx cases, stage by stage (issue #434).

    uv run python3 validation/scripts/laplace_fit_cost.py [ROOT] [--redraw]

Measures every stage listed in `validation/laplace_fit_cost/stages.json` (a label and the commit
that landed it) in one sitting on this machine: each commit is checked out in a worktree under
`target/`, its `mantra` binary built there in release with a shared target directory, and run on
this tree's case inputs (`validation/ferx/cases/<case>`, the start the FeRx benchmarks use: the
case's first point). One instrument for every stage: the `mantra fit` command line, one thread.

Each arm is a case, an optimizer and a backend: `rtr`, `rtr` with the conventional trust-region
step (issue #413, no box), `lbfgs` and `bfgs`, each on the plan's own backend; on
`warfarin_ode_laplace` also with `--generic-ode-backend integrator`, as the FeRx benchmarks run it.
Each arm records its median wall time over its repeats, its iterations, the evaluations its
iterations record, and a hash of the fit's output bytes; every stage must give every arm the same
bytes, since issue #434 changes the cost of a fit and never its result. A run capped at one
iteration (`lbfgs`) gives each case's fixed cost. At the last stage only, the declared
realizations (`DECLARED`: the factored joint pass, under which `auto` gives the gradient-only
optimizers the adjoint gradient, the same with the closure held, the adjoint on the direct pass, and
on `mm_oral_ode` the `tsit45_jet` stepper at every derivative order, direct and factored) run on
their cases, a refusal by name recorded as one; they are not the default's bits and are
compared with the last stage's default arm. FeRx's rows are read from the committed optimizer
benchmark, not rerun. Writes `reports/laplace_fit_cost.json` and
`assets/laplace_fit_cost.{png,svg}`; the README is rendered by `render_laplace_fit_cost.py`.
"""

import argparse
import copy
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = "validation/laplace_fit_cost"
WORKTREE = "target/laplace-fit-cost-worktree"
TARGET = "target/laplace-fit-cost-target"
CASES = ["one_cpt_iv_bolus", "warfarin_laplace", "warfarin_block_omega_laplace", "two_cpt_iv",
         "warfarin_ode_laplace", "mm_oral_ode"]
OPTIMIZERS = {
    "rtr": ["--optimizer", "rtr"],
    "rtr conventional": ["--optimizer", "rtr", "--trust-region-step", "conventional"],
    "lbfgs": ["--optimizer", "lbfgs"],
    "bfgs": ["--optimizer", "bfgs"],
}
# The order the tables read the arms in: the gradient-only optimizers, then the trust regions.
REPORTED = sorted(OPTIMIZERS, key=lambda name: name.startswith("rtr"))
# The FeRx benchmarks force the integrator on this affine case; the plan's own backend is the
# matrix exponential.
INTEGRATOR_ARMS = {"warfarin_ode_laplace"}
# FeRx's comparable optimizers (`bench_optimizers.py`); its `trust_region` refuses the Laplace
# objective by name (`E_OPTIMIZER_AGQ`) and has no row.
FERX_PAIRS = {"lbfgs": "nlopt_lbfgs", "bfgs": "bfgs"}
# Declared realizations (issue #434), run at the last stage only, on the plan's own backend: they
# are not the default's bits, so they have no place in the same-bytes gate. Each is compared with
# the last stage's default arm. Under `auto` the factored pass gives `lbfgs` and `bfgs` the adjoint
# gradient; "factored closure" holds the closure to show what the adjoint adds, and "adjoint" is
# the adjoint on the direct pass. The `tsit45_jet` stepper at every derivative order (declared;
# its steps read the state alone, so the factored pass covers it) runs on the integrated case
# only, where a stepper applies. Each entry: flags, optimizers, cases.
TSIT45_JET = [flag for order in ("value-only", "first-order", "second-order", "higher-order")
              for flag in (f"--generic-ode-solver-{order}", "tsit45_jet")]
INTEGRATED = ("mm_oral_ode",)
PREDICTOR = ["--eta-predictor", "accepted-step", "--laplace-gradient-backend", "full-implicit-closure"]
DECLARED = {
    "factored": (["--joint-pass", "factored"], OPTIMIZERS, CASES),
    "factored closure": (["--joint-pass", "factored", "--laplace-gradient-backend", "full-implicit-closure"],
                         ("lbfgs", "bfgs"), CASES),
    "adjoint": (["--laplace-gradient-backend", "implicit-adjoint"], ("lbfgs", "bfgs"), CASES),
    "tsit45_jet": (TSIT45_JET, OPTIMIZERS, INTEGRATED),
    "factored tsit45_jet": (["--joint-pass", "factored", *TSIT45_JET], OPTIMIZERS, INTEGRATED),
    # The trust regions with the declared eta predictor (issue #138), which takes the closure's
    # gradient; `rtr` with its adaptive curvature as well (issue #256).
    "factored tsit45_jet predictor": (["--joint-pass", "factored", *TSIT45_JET, *PREDICTOR],
                                      ("rtr conventional",), INTEGRATED),
    "factored tsit45_jet adaptive predictor": (["--joint-pass", "factored", *TSIT45_JET, *PREDICTOR,
                                                "--rtr-curvature", "adaptive"], ("rtr",), INTEGRATED),
}
FERX_REPORT = "validation/ferx/reports/optimizer_benchmark.json"
QUICK_SECONDS = 2.0


def sh(command, cwd, capture=False, env=None):
    result = subprocess.run(command, cwd=cwd, check=True, text=True, env=env,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def worktree(root, revision):
    path = root / WORKTREE
    if path.exists():
        sh(["git", "checkout", "-q", "-f", "--detach", revision], path)
        sh(["git", "clean", "-fdq"], path)
    else:
        sh(["git", "worktree", "add", "-q", "--detach", str(path), revision], root)
    return path


def start_model(root, case, out):
    """The case's template at its first point, as the FeRx benchmarks start it."""
    directory = root / "validation/ferx/cases" / case
    model = json.loads((directory / "mantra/model.template.json").read_text())
    point = json.loads((directory / "points.json").read_text())[0]["mantra"]
    scientific = model["scientific_model"]
    for parameter in scientific["parameters"]:
        if parameter["id"] in point["parameters"]:
            parameter["value"] = point["parameters"][parameter["id"]]
    scientific["random_effects"][0]["covariance"] = point["covariance"]
    path = out / f"{case}.model.json"
    path.write_bytes(json.dumps(model).encode())
    return path


def arms():
    for case in CASES:
        for optimizer in OPTIMIZERS:
            yield case, optimizer, "plan"
            if case in INTEGRATOR_ARMS:
                yield case, optimizer, "integrator"


def fit(binary, root, case, model, optimizer, backend, out, max_iterations=300, extra=()):
    directory = root / "validation/ferx/cases" / case
    mapping = json.loads((directory / "mapping.json").read_text())
    output = out / "fit.json"
    output.unlink(missing_ok=True)
    command = [str(binary), "fit", str(model), str(directory / "mantra/events.json"),
               *OPTIMIZERS[optimizer], *extra, "--threads", "1", "--max-iterations", str(max_iterations),
               "--no-uncertainty", "--output", str(output)]
    if backend == "integrator":
        command += ["--generic-ode-backend", "integrator"]
    if mapping.get("mantra_ode_solver") and "--generic-ode-solver-value-only" not in extra:
        command += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
    if "--joint-pass" not in extra:
        # The default is `auto` since issue #476; an arm that names no pass is the direct one.
        command += ["--joint-pass", "direct"]
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    start = time.perf_counter()
    done = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if done.returncode != 0:
        return {"failed": (done.stderr.strip().splitlines() or ["no output"])[-1][:240], "wall_seconds": wall}
    raw = output.read_bytes()
    result = json.loads(raw)
    evaluations = {}
    for iteration in result["iterations"]:
        for kind, count in (iteration.get("evaluations") or {}).items():
            evaluations[kind] = evaluations.get(kind, 0) + count
    return {"wall_seconds": wall, "iterations": len(result["iterations"]), "converged": result["converged"],
            "objective": result["objective"], "evaluations": evaluations,
            "gradient_backend": result.get("laplace_gradient_backend"),
            "output_sha256": hashlib.sha256(raw).hexdigest()}


def timed(binary, root, case, model, optimizer, backend, out, max_iterations=300, extra=()):
    """Median wall over five runs (three past `QUICK_SECONDS`); every run must give the same bytes."""
    runs = [fit(binary, root, case, model, optimizer, backend, out, max_iterations, extra)]
    if "failed" in runs[0]:
        return runs[0]
    repeats = 5 if runs[0]["wall_seconds"] < QUICK_SECONDS else 3
    while len(runs) < repeats:
        runs.append(fit(binary, root, case, model, optimizer, backend, out, max_iterations, extra))
    if len({r.get("output_sha256") for r in runs}) != 1:
        raise SystemExit(f"{case} {optimizer} {backend}: repeats gave different output bytes")
    walls = [r["wall_seconds"] for r in runs]
    return {**runs[0], "wall_seconds": statistics.median(walls), "walls": walls}


def measure(root, stage, out, declared=False):
    tree = worktree(root, stage["revision"])
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / TARGET))
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-cli"], tree, env=env)
    binary = root / TARGET / "release" / "mantra"
    models = {case: start_model(root, case, out) for case in CASES}
    rows = []
    for case, optimizer, backend in arms():
        row = timed(binary, root, case, models[case], optimizer, backend, out)
        rows.append({"case": case, "optimizer": optimizer, "backend": backend, **row})
        print(f"  {case:30s} {optimizer:17s} {backend:10s} "
              + (f"FAILED {row['failed']}" if "failed" in row else f"{row['wall_seconds'] * 1000:9.1f} ms "
                 f"{row['iterations']:4d} iterations"), file=sys.stderr)
    fixed = []
    for case in CASES:
        row = timed(binary, root, case, models[case], "lbfgs", "plan", out, max_iterations=1)
        fixed.append({"case": case, "wall_seconds": row["wall_seconds"]})
    result = {"arms": rows, "fixed": fixed}
    if declared:
        result["declared"] = []
        for realization, (flags, optimizers, cases) in DECLARED.items():
            for case in cases:
                for optimizer in optimizers:
                    row = timed(binary, root, case, models[case], optimizer, "plan", out, extra=flags)
                    result["declared"].append({"realization": realization, "case": case,
                                               "optimizer": optimizer, **row})
                    print(f"  {realization:17s} {case:30s} {optimizer:17s} "
                          + (f"REFUSED {row['failed']}" if "failed" in row
                             else f"{row['wall_seconds'] * 1000:9.1f} ms {row['iterations']:4d} iterations"),
                          file=sys.stderr)
    return result


def ferx_reference(root):
    report = json.loads((root / FERX_REPORT).read_text())
    rows = [{"case": r["case"], "optimizer": r["optimizer"], "wall_seconds": r["wall_seconds"],
             "iterations": r.get("iterations"), "converged": r.get("converged")}
            for r in report["rows"] if r["tool"] == "ferx" and r["optimizer"] in FERX_PAIRS.values()
            and not r.get("failed")]
    return {"report": FERX_REPORT, "head": report.get("head"), "rows": rows}


def figure(report, assets):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import dashboard_style as style

    from matplotlib.colors import LinearSegmentedColormap

    style.use()
    stages = report["stages"]
    # The stages are ordered, so they take one sequential ramp; the declared bar and FeRx keep
    # colours of their own.
    ramp = LinearSegmentedColormap.from_list("stages", [style.PURPLE, style.BLUE, style.TEAL])
    colours = [ramp(k / max(1, len(stages) - 1)) for k in range(len(stages))]
    ferx = {(r["case"], r["optimizer"]): r["wall_seconds"] for r in report["ferx"]["rows"]}
    # FeRx's trust region refuses the Laplace objective, so its `nlopt_lbfgs` is the line on both.
    panels = [("lbfgs", "nlopt_lbfgs"), ("rtr", "nlopt_lbfgs")]
    declared = stages[-1]["result"].get("declared", [])
    hatched = [(realization, hatch) for realization, hatch in (("factored", "////"), ("factored tsit45_jet", "xxx"),
                                                               ("factored tsit45_jet adaptive predictor", "..."))
               if any(r["realization"] == realization and "failed" not in r for r in declared)]
    series = len(stages) + len(hatched)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    width = 0.8 / series

    def offset(k):
        return (k - (series - 1) / 2) * width

    for ax, (optimizer, pair) in zip(axes, panels):
        for k, stage in enumerate(stages):
            walls = []
            for case in CASES:
                row = next(r for r in stage["result"]["arms"]
                           if r["case"] == case and r["optimizer"] == optimizer and r["backend"] == "plan")
                walls.append(row["wall_seconds"] * 1000)
            ax.bar([i + offset(k) for i in range(len(CASES))], walls, width,
                   color=colours[k], label=stage["label"])
        # The declared realizations at the last stage, where they cover the case.
        for j, (realization, hatch) in enumerate(hatched):
            for i, case in enumerate(CASES):
                row = next((r for r in declared if r["realization"] == realization and r["case"] == case
                            and r["optimizer"] == optimizer and "failed" not in r), None)
                if row:
                    ax.bar(i + offset(len(stages) + j), row["wall_seconds"] * 1000, width, color=style.BG_CARD,
                           edgecolor=style.ORANGE, hatch=hatch)
        if pair:
            for i, case in enumerate(CASES):
                if (case, pair) in ferx:
                    ax.plot([i - 0.42, i + 0.42], [ferx[(case, pair)] * 1000] * 2, color=style.PINK,
                            linestyle="--", linewidth=1.4)
        ax.set_yscale("log")
        ax.set_xticks(range(len(CASES)), CASES, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("median wall per fit (ms, one thread)")
        ax.set_title(f"`{optimizer}`, the plan's own backend", fontsize=10)
    handles = [Patch(color=colours[k], label=s["label"]) for k, s in enumerate(stages)]
    for realization, hatch in hatched:
        handles.append(Patch(facecolor=style.BG_CARD, edgecolor=style.ORANGE, hatch=hatch,
                             label=f"last stage, declared `{realization}`"))
    handles.append(Line2D([], [], color=style.PINK, linestyle="--",
                          label="FeRx `nlopt_lbfgs` (committed benchmark; its trust region refuses Laplace)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("A LaplaceContinuous fit's wall time by stage (issue #434); every stage gives the default's "
                 "output bytes; hatched bars are declared realizations", fontsize=12)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(assets / f"laplace_fit_cost.{ext}", dpi=150 if ext == "png" else None,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--redraw", action="store_true", help="redraw the figure from the report, running nothing")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    path = layer / "reports" / "laplace_fit_cost.json"
    if args.redraw:
        figure(json.loads(path.read_text()), layer / "assets")
        return
    plan = json.loads((layer / "stages.json").read_text())
    load = os.getloadavg()
    stages = []
    with tempfile.TemporaryDirectory(prefix="laplace_fit_cost_") as tmp:
        for k, stage in enumerate(plan["stages"]):
            print(f"{stage['label']}: {stage['revision'][:10]}", file=sys.stderr)
            last = k == len(plan["stages"]) - 1
            stages.append({**stage, "result": measure(root, stage, Path(tmp), declared=last)})
    report = {"schema": "mantra.laplace-fit-cost/v1alpha1", "issue": 434, "threads": 1,
              "host": os.uname().machine + " " + os.uname().sysname,
              "load_average_at_start": load, "stages": stages, "ferx": ferx_reference(root)}
    evidence_provenance.stamp(report, root)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer / "assets")
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
