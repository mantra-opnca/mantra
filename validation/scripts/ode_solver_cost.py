#!/usr/bin/env python3
"""The cost of an integrated `generic_ode` fit, stage by stage (issue #437).

    uv run python3 validation/scripts/ode_solver_cost.py [ROOT] [--redraw]

Measures every stage listed in `validation/ode_solver_cost/stages.json` (a label and the commit
that landed it) in one sitting on this machine, as `laplace_fit_cost.py` does: each commit checked
out in a worktree under `target/`, its `mantra` built there in release with a shared target
directory, and run on this tree's FeRx case inputs at the case's first point, one thread.

Two cases whose ODE the integrator steps: `mm_oral_ode` (Michaelis-Menten, the plan's own
backend) and `warfarin_ode_laplace` under `--generic-ode-backend integrator`, as the FeRx
benchmarks run it. Four optimizers: `lbfgs`, `bfgs`, `rtr` and `rtr` with the conventional step.

At every stage, two realizations form the same-bytes gate, since a stage that holds bits must
give every arm the baseline's output bytes: the default (`default`) and the factored joint pass
under `tsit45_jet` at every derivative order (`factored tsit45_jet`), which the flat drive of
issue #437 now runs.

At the last stage only, the declared realizations (`DECLARED`), each at the default tolerances
and at FeRx's (`--generic-ode-rtol 1e-11 --generic-ode-atol 1e-13`): the factored pass under
`vern7_jet`, under either pair with the affine split, and under `tsit45_jet` with the declared
eta predictor; a refusal by name is recorded as one. They are compared with the last stage's
default by objective. A tolerance ladder (`LADDER`, lever 5 of the issue: measured, not built)
runs the factored `vern7_jet` fit at four relative tolerances. The lane loop (`LANES`) runs a
three-node adaptive Gauss-Hermite `rtr` fit under `vern7_jet` with no lanes and with four: the
two fits must agree apart from the lane counts.

FeRx (`ferx_fit` from `validation/ferx/harness`, the case's model with the dense `block_omega` that
MANTRA estimates, as `bench_optimizers.py` runs it, one thread) is timed in the same sitting at
MANTRA's default tolerances (1e-8/1e-10) and at FeRx's (1e-11/1e-13), its objective recorded. FeRx
does not integrate `warfarin_ode_laplace`: its `ode_method = auto` resolves to its exact linear route
for an `[odes]` program structurally affine in the states that reads no model time and has no
absorption forcing (ferx-core f636379, `OdeSpec::effective_solver_opts` in
`crates/ferx-model/src/ode/predictions.rs`), which propagates the system by a degree-13 Pade matrix
exponential with an error at roundoff, not at `ode_reltol` (`crates/ferx-model/src/ode/linear.rs`).
So the case is set against MANTRA's own backend for it, also the matrix exponential, chosen by the
same structural test (`OWN_BACKEND`), never against the integrated rows; the verify script holds
FeRx's objective there the same to the bit at both tolerances. `mm_oral_ode`'s Michaelis-Menten
term is not affine, so FeRx integrates it. Writes `reports/ode_solver_cost.json` and `assets/ode_solver_cost.{png,svg}`;
the README is rendered by `render_ode_solver_cost.py`.
"""

import argparse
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
from ferx_inputs import dense_omega  # noqa: E402

LAYER = "validation/ode_solver_cost"
WORKTREE = "target/ode-solver-cost-worktree"
TARGET = "target/ode-solver-cost-target"
CASES = ["mm_oral_ode", "warfarin_ode_laplace"]
# The FeRx benchmarks force the integrator on this affine case; the plan's own backend is the
# matrix exponential, which steps nothing.
INTEGRATOR = {"warfarin_ode_laplace"}
OPTIMIZERS = {
    "lbfgs": ["--optimizer", "lbfgs"],
    "bfgs": ["--optimizer", "bfgs"],
    "rtr": ["--optimizer", "rtr"],
    "rtr conventional": ["--optimizer", "rtr", "--trust-region-step", "conventional"],
}
FERX_TOLERANCE = ["--generic-ode-rtol", "1e-11", "--generic-ode-atol", "1e-13"]
TOLERANCES = {"default": [], "ferx": FERX_TOLERANCE}


def stepper(method):
    return [flag for order in ("value-only", "first-order", "second-order", "higher-order")
            for flag in (f"--generic-ode-solver-{order}", method)]


FACTORED = ["--joint-pass", "factored"]
PREDICTOR = ["--eta-predictor", "accepted-step", "--laplace-gradient-backend", "full-implicit-closure"]
SPLIT = ["--generic-ode-backend", "affine_split"]
# The same-bytes gate, at every stage.
GATED = {
    "default": [],
    "factored tsit45_jet": [*FACTORED, *stepper("tsit45_jet")],
}
# Declared realizations at the last stage: flags, optimizers, cases.
DECLARED = {
    "factored tsit45_jet": ([*FACTORED, *stepper("tsit45_jet")], OPTIMIZERS, CASES),
    "factored vern7_jet": ([*FACTORED, *stepper("vern7_jet")], OPTIMIZERS, CASES),
    "factored tsit45_jet affine_split": ([*FACTORED, *stepper("tsit45_jet"), *SPLIT], OPTIMIZERS, CASES),
    "factored vern7_jet affine_split": ([*FACTORED, *stepper("vern7_jet"), *SPLIT], OPTIMIZERS, CASES),
    "factored tsit45_jet predictor": ([*FACTORED, *stepper("tsit45_jet"), *PREDICTOR],
                                      ("rtr conventional",), CASES),
}
# Lever 5, measured only: the factored `vern7_jet` fit at four relative tolerances (absolute
# tolerance a hundredth of it).
LADDER = {"rtols": [1e-6, 1e-8, 1e-10, 1e-11], "optimizers": ("lbfgs", "rtr"), "case": "mm_oral_ode"}
# The lane loop: a three-node adaptive Gauss-Hermite fit, whose second-order node passes it runs.
LANES = {"flags": ["--agq-nodes", "3", *stepper("vern7_jet")], "optimizer": "rtr", "counts": [1, 4]}
LANE_KEYS = {"lanes", "passes_offered_to_lanes", "passes_in_lanes"}
FERX_FIT = "validation/ferx/harness/target/release/ferx_fit"
FERX_PAIRS = {"lbfgs": "nlopt_lbfgs", "bfgs": "bfgs"}
# FeRx's ODE tolerances, passed to the harness (which reads no `[fit_options]`): MANTRA's default, and
# the 1e-11/1e-13 the FeRx case files declare (`validation/ferx/cases/*/ferx/model.ferx`). FeRx's
# own default is 1e-4/1e-6 (`DEFAULT_RELTOL`, ferx-core f636379).
FERX_TOLERANCES = {"default": ["1e-8", "1e-10"], "ferx": ["1e-11", "1e-13"]}
# `warfarin_ode_laplace` on its own backend (the matrix exponential), where FeRx is compared.
OWN_BACKEND = {
    "case": "warfarin_ode_laplace",
    "realizations": {
        "default": (["--generic-ode-backend", "auto"], tuple(OPTIMIZERS)),
        "factored": (["--generic-ode-backend", "auto", *FACTORED], tuple(OPTIMIZERS)),
        "factored predictor": (["--generic-ode-backend", "auto", *FACTORED, *PREDICTOR], ("rtr conventional",)),
    },
}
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


def strip_lanes(value):
    if isinstance(value, dict):
        return {k: strip_lanes(v) for k, v in value.items() if k not in LANE_KEYS}
    if isinstance(value, list):
        return [strip_lanes(v) for v in value]
    return value


def fit(binary, root, case, model, optimizer, out, extra=()):
    directory = root / "validation/ferx/cases" / case
    mapping = json.loads((directory / "mapping.json").read_text())
    output = out / "fit.json"
    output.unlink(missing_ok=True)
    command = [str(binary), "fit", str(model), str(directory / "mantra/events.json"),
               *OPTIMIZERS[optimizer], *extra, "--threads", "1", "--max-iterations", "300",
               "--no-uncertainty", "--output", str(output)]
    if case in INTEGRATOR and "--generic-ode-backend" not in extra:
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
    lanes = [o.get("passes_in_lanes", 0) for o in _walk(result) if isinstance(o, dict)]
    return {"wall_seconds": wall, "iterations": len(result["iterations"]), "converged": result["converged"],
            "objective": result["objective"], "output_sha256": hashlib.sha256(raw).hexdigest(),
            "result_without_lane_counts_sha256": hashlib.sha256(
                json.dumps(strip_lanes(result), sort_keys=True).encode()).hexdigest(),
            "passes_in_lanes": sum(lanes)}


def _walk(value):
    yield value
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)


def timed(binary, root, case, model, optimizer, out, extra=()):
    """Median wall over five runs (three past `QUICK_SECONDS`); every run must give the same bytes."""
    runs = [fit(binary, root, case, model, optimizer, out, extra)]
    if "failed" in runs[0]:
        return runs[0]
    repeats = 5 if runs[0]["wall_seconds"] < QUICK_SECONDS else 3
    while len(runs) < repeats:
        runs.append(fit(binary, root, case, model, optimizer, out, extra))
    if len({r["output_sha256"] for r in runs}) != 1:
        raise SystemExit(f"{case} {optimizer} {extra}: repeats gave different output bytes")
    walls = [r["wall_seconds"] for r in runs]
    return {**runs[0], "wall_seconds": statistics.median(walls), "walls": walls}


def report_row(label, row):
    print(f"  {label:70s} " + (f"REFUSED {row['failed']}" if "failed" in row
                                else f"{row['wall_seconds'] * 1000:9.1f} ms {row['iterations']:4d} iterations"),
          file=sys.stderr)


def measure(root, stage, out, last=False):
    tree = worktree(root, stage["revision"])
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / TARGET))
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-cli"], tree, env=env)
    binary = root / TARGET / "release" / "mantra"
    models = {case: start_model(root, case, out) for case in CASES}
    result = {"arms": []}
    for realization, flags in GATED.items():
        for case in CASES:
            for optimizer in OPTIMIZERS:
                row = timed(binary, root, case, models[case], optimizer, out, flags)
                result["arms"].append({"realization": realization, "case": case, "optimizer": optimizer, **row})
                report_row(f"{realization} {case} {optimizer}", row)
    if not last:
        return result
    result["declared"] = []
    for realization, (flags, optimizers, cases) in DECLARED.items():
        for tolerance, tolerance_flags in TOLERANCES.items():
            for case in cases:
                for optimizer in optimizers:
                    row = timed(binary, root, case, models[case], optimizer, out, [*flags, *tolerance_flags])
                    result["declared"].append({"realization": realization, "tolerance": tolerance,
                                               "case": case, "optimizer": optimizer, **row})
                    report_row(f"{realization} {tolerance} {case} {optimizer}", row)
    for tolerance, tolerance_flags in TOLERANCES.items():
        if tolerance == "default":
            continue
        for case in CASES:
            for optimizer in OPTIMIZERS:
                row = timed(binary, root, case, models[case], optimizer, out, tolerance_flags)
                result["declared"].append({"realization": "default", "tolerance": tolerance,
                                           "case": case, "optimizer": optimizer, **row})
                report_row(f"default {tolerance} {case} {optimizer}", row)
    result["ladder"] = []
    for rtol in LADDER["rtols"]:
        flags = [*FACTORED, *stepper("vern7_jet"), "--generic-ode-rtol", repr(rtol),
                 "--generic-ode-atol", repr(rtol * 1e-2)]
        for optimizer in LADDER["optimizers"]:
            row = timed(binary, root, LADDER["case"], models[LADDER["case"]], optimizer, out, flags)
            result["ladder"].append({"rtol": rtol, "optimizer": optimizer, **row})
            report_row(f"ladder {rtol:g} {optimizer}", row)
    result["lanes"] = []
    for case in CASES:
        for count in LANES["counts"]:
            flags = [*LANES["flags"], *(["--lanes", str(count)] if count > 1 else [])]
            row = timed(binary, root, case, models[case], LANES["optimizer"], out, flags)
            result["lanes"].append({"case": case, "lanes": count, **row})
            report_row(f"lanes {count} {case}", row)
    result["own_backend"] = []
    case = OWN_BACKEND["case"]
    for realization, (flags, optimizers) in OWN_BACKEND["realizations"].items():
        for optimizer in optimizers:
            row = timed(binary, root, case, models[case], optimizer, out, flags)
            result["own_backend"].append({"realization": realization, "case": case, "optimizer": optimizer, **row})
            report_row(f"own backend {realization} {case} {optimizer}", row)
    return result


def ferx_measured(root, out):
    """FeRx's comparable optimizers on each case at each tolerance, timed as the MANTRA arms are."""
    binary = root / FERX_FIT
    if not binary.is_file():
        raise SystemExit(f"{FERX_FIT} is not built: cargo build --release in validation/ferx/harness")
    env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")
    rows = []
    for case in CASES:
        directory = root / "validation/ferx/cases" / case
        model = out / f"{case}.dense.ferx"
        model.write_bytes(dense_omega((directory / "ferx/model.ferx").read_text()).encode())
        for tolerance, tolerance_args in FERX_TOLERANCES.items():
            for optimizer in FERX_PAIRS.values():
                walls, document = [], None
                while len(walls) < (5 if not walls or walls[0] < QUICK_SECONDS else 3):
                    start = time.perf_counter()
                    done = subprocess.run([str(binary), str(model), str(directory / "ferx/data.csv"), optimizer,
                                           *tolerance_args], cwd=root, env=env, capture_output=True, text=True)
                    walls.append(time.perf_counter() - start)
                    if done.returncode != 0:
                        raise SystemExit(f"ferx {case} {optimizer} {tolerance}: {done.stderr.strip()[-300:]}")
                    document = json.loads(done.stdout)
                row = {"case": case, "optimizer": optimizer, "tolerance": tolerance,
                       "ode_tolerance": "/".join(tolerance_args), "wall_seconds": statistics.median(walls),
                       "walls": walls, "iterations": document["n_iterations"], "converged": document["converged"],
                       "objective": document["ofv"]}
                rows.append(row)
                print(f"  ferx {optimizer} {tolerance} {case:50s} {row['wall_seconds'] * 1000:9.1f} ms "
                      f"{row['iterations']:4d} iterations", file=sys.stderr)
    return {"harness": FERX_FIT, "model": "the case's FeRx model with a dense block_omega", "rows": rows}


def figure(report, assets):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import dashboard_style as style

    style.use()
    stages = report["stages"]
    last = stages[-1]["result"]
    ramp = LinearSegmentedColormap.from_list("stages", [style.PURPLE, style.BLUE, style.TEAL])
    colours = [ramp(k / max(1, len(stages) - 1)) for k in range(len(stages))]
    ferx = {(r["case"], r["optimizer"], r["tolerance"]): r["wall_seconds"] for r in report["ferx"]["rows"]}
    ferx_styles = {"default": "--", "ferx": ":"}
    # The factored `tsit45_jet` arm at every stage, then the declared steppers at the last.
    declared = [("factored vern7_jet", "default", "////"), ("factored vern7_jet", "ferx", "xxx")]
    series = len(stages) + len(declared)
    width = 0.8 / series
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    optimizers = list(OPTIMIZERS)

    def offset(k):
        return (k - (series - 1) / 2) * width

    for ax, case in zip(axes, CASES):
        heights = []
        for k, stage in enumerate(stages):
            walls = [next(r for r in stage["result"]["arms"] if r["realization"] == "factored tsit45_jet"
                          and r["case"] == case and r["optimizer"] == o).get("wall_seconds", 0) * 1000
                     for o in optimizers]
            ax.bar([i + offset(k) for i in range(len(optimizers))], walls, width, color=colours[k])
            heights += [w for w in walls if w > 0]
        for j, (realization, tolerance, hatch) in enumerate(declared):
            for i, optimizer in enumerate(optimizers):
                row = next((r for r in last["declared"] if r["realization"] == realization
                            and r["tolerance"] == tolerance and r["case"] == case
                            and r["optimizer"] == optimizer and "failed" not in r), None)
                if row:
                    ax.bar(i + offset(len(stages) + j), row["wall_seconds"] * 1000, width, color=style.BG_CARD,
                           edgecolor=style.ORANGE, hatch=hatch)
                    heights.append(row["wall_seconds"] * 1000)
        for i, optimizer in enumerate(optimizers):
            pair = FERX_PAIRS.get(optimizer)
            # FeRx does not integrate a case run here on the integrator: no line where none compares.
            for tolerance, linestyle in ferx_styles.items():
                if pair and case not in INTEGRATOR and (case, pair, tolerance) in ferx:
                    wall = ferx[(case, pair, tolerance)] * 1000
                    ax.plot([i - 0.42, i + 0.42], [wall] * 2, color=style.PINK, linestyle=linestyle, linewidth=1.4)
                    heights.append(wall)
        ax.set_yscale("log")
        # A log axis's autoscaled floor sits at the shortest bar's top, which hides that bar.
        ax.set_ylim(bottom=min(heights) / 1.6)
        low, high = ax.get_ylim()
        ticks = [t for t in (50, 100, 200, 300, 500, 1000, 2000, 3000, 5000) if low <= t <= high]
        ax.minorticks_off()
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xticks(range(len(optimizers)), optimizers, fontsize=9)
        ax.set_ylabel("median wall per fit (ms, one thread)")
        ax.set_title(f"`{case}`" + (", integrator backend" if case in INTEGRATOR else ""), fontsize=10)
    handles = [Patch(color=colours[k], label=f"{s['label']}: factored `tsit45_jet`") for k, s in enumerate(stages)]
    handles += [Patch(facecolor=style.BG_CARD, edgecolor=style.ORANGE, hatch=hatch,
                      label=f"last stage, factored `vern7_jet` at {'/'.join(FERX_TOLERANCES[tolerance])}")
                for _, tolerance, hatch in declared]
    handles += [Line2D([], [], color=style.PINK, linestyle=linestyle,
                       label=f"FeRx at {'/'.join(FERX_TOLERANCES[tolerance])} (same sitting)")
                for tolerance, linestyle in ferx_styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("An integrated generic_ode fit's wall time by stage (issue #437); every stage gives the "
                 "baseline's bytes; hatched bars are declared", fontsize=12)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(assets / f"ode_solver_cost.{ext}", dpi=150 if ext == "png" else None,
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
    path = layer / "reports" / "ode_solver_cost.json"
    if args.redraw:
        figure(json.loads(path.read_text()), layer / "assets")
        return
    plan = json.loads((layer / "stages.json").read_text())
    load = os.getloadavg()
    stages = []
    with tempfile.TemporaryDirectory(prefix="ode_solver_cost_") as tmp:
        for k, stage in enumerate(plan["stages"]):
            print(f"{stage['label']}: {stage['revision'][:10]}", file=sys.stderr)
            last = k == len(plan["stages"]) - 1
            stages.append({**stage, "result": measure(root, stage, Path(tmp), last=last)})
        print("ferx", file=sys.stderr)
        ferx = ferx_measured(root, Path(tmp))
    report = {"schema": "mantra.ode-solver-cost/v1alpha1", "issue": 437, "threads": 1,
              "host": os.uname().machine + " " + os.uname().sysname,
              "load_average_at_start": load, "stages": stages, "ferx": ferx}
    evidence_provenance.stamp(report, root)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer / "assets")
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
