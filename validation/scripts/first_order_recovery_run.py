#!/usr/bin/env python3
"""Issue #305's poor-start ablation (`validation/first_order_recovery`): every arm on the same
fixtures and starts, every failure in its denominator.

    first_order_recovery_run.py ROOT --phase smoke|pilot|held_out [--jobs N]

* `smoke` (every commit, `just validation`): the linear mixed model, its ordinary start and one
  adverse start, every arm. Writes `reports/ablation_smoke.json`.
* `pilot` (on demand): the development fixtures and a declared fraction of their starts. Writes
  `reports/pilot.json`. Its purpose is to set the protocol's thresholds, so it applies none.
* `held_out` (on demand, after the freeze): the held-out fixtures and every start. Refuses to run
  unless `protocol.json` is frozen and its recorded digest is this protocol's. Writes
  `reports/held_out.json`.

Arms, each a `mantra.fit-pipeline-request` (or, for the multistart control, `mantra fit
--optimizer multistart`), with the same final stage (`LaplaceContinuous / rtr`, its own budget):

1. `direct_laplace`: the final stage alone, from the start.
2. `fo_chart_quasi_newton`: the first-order objective under a BFGS step in the chart's raw
   coordinates, then the final stage.
3. `fo_fisher_line_search`: the first-order objective under the full-Fisher natural-gradient
   direction and the shared Armijo rules, then the final stage.
4. `fo_fisher_trust_region`: the first-order recovery step (`full-fisher-rao-trust-region`), then
   the final stage.
5. `laplace_trust_region_control`: a budget-limited `rtr` stage on the final objective, then a
   fresh final stage from it.
6. `conditional_moment` (#307): not run until #307 lands; listed so its rows exist.
7. `multistart_laplace`: Sobol' multistart around the start, its local fits the final stage.

The FO stages run under `allow_finite_seed`: a finite budget-limited initializer is a start for
the final stage (declared in each request). A run's outcome is the final stage's: whether it is a
valid converged `LaplaceContinuous` fit, its conditional-Hessian audit, its objective's gap to
the fixture's reference (an `rtr` fit from the truth with four times the budget), and the cost of
the whole arm (wall seconds, single-threaded, and stage evaluations).
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402

ARMS = [
    "direct_laplace",
    "fo_chart_quasi_newton",
    "fo_fisher_line_search",
    "fo_fisher_trust_region",
    "laplace_trust_region_control",
    "its_laplace",
    "fo_its_laplace",
    "multistart_laplace",
]
# The iterative two-stage arms (issue #307, amendment 1): each judged against direct_laplace by the
# frozen decision rule, beside the FO verdict.
ITS_ARMS = ["its_laplace", "fo_its_laplace"]


def load(path):
    return json.loads(Path(path).read_text())


def protocol_digest(protocol):
    """The digest the freeze records: the protocol without its own digest field."""
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def final_stage(protocol, stage_id="laplace", source=None):
    stage = {"id": stage_id, "optimizer": "rtr",
             "config": {"max_iterations": protocol["budgets"]["final_stage_iterations"]}}
    if source:
        stage["from"] = source
    return stage


def first_order_stage(protocol, control):
    rules = {"preset": "provisional_v0", "calibrated": False, "step_control": control,
             "initial_radius": 1.0, "acceptance_ratio": 1e-4, "shrink_below": 0.25, "shrink_factor": 0.25,
             "grow_above": 0.75, "grow_factor": 2.0, "radius_min": 1e-10, "radius_max": 1e4,
             "max_evaluations": protocol["budgets"]["first_order_evaluations"]}
    if protocol.get("first_order_rules"):
        rules.update(protocol["first_order_rules"])
        rules["step_control"] = control
    return {"id": "fo", "optimizer": "full-fisher-rao-trust-region", "continuation": "allow_finite_seed",
            "config": {"max_iterations": protocol["budgets"]["first_order_iterations"],
                       "population_objective": {"kind": "first_order_gaussian_continuous"},
                       "fisher_rao": rules}}


def its_stage(protocol, source=None):
    stage = {"id": "its", "optimizer": "iterative-two-stage", "continuation": "allow_finite_seed",
             "config": {"max_iterations": protocol["budgets"]["its_iterations"],
                        "population_objective": {"kind": "iterative_two_stage_gaussian"}}}
    if source:
        stage["from"] = source
    return stage


def pipeline(protocol, arm):
    stages = {
        "direct_laplace": [final_stage(protocol)],
        "fo_chart_quasi_newton": [first_order_stage(protocol, "chart_quasi_newton"), final_stage(protocol, source="fo")],
        "fo_fisher_line_search": [first_order_stage(protocol, "line_search"), final_stage(protocol, source="fo")],
        "fo_fisher_trust_region": [first_order_stage(protocol, "trust_region"), final_stage(protocol, source="fo")],
        "laplace_trust_region_control": [
            {"id": "laplace_short", "optimizer": "rtr", "continuation": "allow_finite_seed",
             "config": {"max_iterations": protocol["budgets"]["control_short_iterations"]}},
            final_stage(protocol, source="laplace_short"),
        ],
        "its_laplace": [its_stage(protocol), final_stage(protocol, source="its")],
        "fo_its_laplace": [first_order_stage(protocol, "trust_region"), its_stage(protocol, source="fo"),
                           final_stage(protocol, source="its")],
    }[arm]
    return {"schema_version": "mantra.fit-pipeline-request/v1alpha1", "stages": stages}


def fixed_labels(evaluation):
    layout = evaluation["layout"]
    span = next(b for b in layout["blocks"] if b["block"] == "fixed")
    return layout["parameters"][span["start"]:span["end"]]


def multistart_request(protocol, labels, model):
    """Sobol' multistart in a box of `offset` chart units around the start, on the fixed effects.
    A real-domain fixed effect on the identity chart has no unit of its own; it is searched in
    units of its own magnitude at the truth (at least one)."""
    m = protocol["multistart"]
    fixed = [p for p in model["scientific_model"]["parameters"] if p["role"] != "residual"]
    assert len(fixed) == len(labels), (labels, [p["id"] for p in fixed])

    def box(p):
        entry = {"target": {"kind": "parameter", "id": p["id"]},
                 "range": {"chart_offset": [-m["offset"], m["offset"]]}}
        if p["domain"] == "real":
            entry["scale"] = max(1.0, abs(p["value"]))
        return entry

    return {
        "schema_version": "mantra.global-search-request/v1alpha2",
        "algorithm": {"kind": "multistart", "starts": m["starts"], "include_package_start": True,
                      "same_optimum_radius": 0.01},
        "coordinates": [box(p) for p in fixed],
        "held": "package_values",
        "box_policy": {"kind": "reflect"},
        "budget": {"evaluations": m["starts"] + 1},
        "seed": 305,
        "polish": {"optimizer": "rtr", "representatives": m["starts"] + 1, "alternative_optimum_tolerance": 1e-3},
    }


def start_package(model, start):
    out = json.loads(json.dumps(model))
    sm = out["scientific_model"]
    for p in sm["parameters"]:
        p["value"] = float(start["parameters"][p["id"]])
    sm["random_effects"][0]["covariance"] = start["covariance"]
    sm["id"] = sm["id"] + "-" + start["id"]
    return out


def run_cli(cli, args):
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    started = time.perf_counter()
    completed = subprocess.run([str(cli), *args], capture_output=True, text=True, env=env)
    return completed, time.perf_counter() - started


def eigen_starts(cli, model_path, events_path, model, protocol, skipped):
    """Perturbations of the truth along the weakest and strongest qualified eigenvectors of its
    first-order Fisher information (eigenvalue above `1e-10` of the largest, the repository's null
    convention), at the declared information distances `d` (theta + d v / sqrt(lambda)). A
    perturbation whose parameters are not finite or whose covariance does not factor is no model
    and is not a start: it is listed in `skipped`, with its reason, never run."""
    completed, _ = run_cli(cli, ["evaluate-population", str(model_path), str(events_path),
                                 "--population-objective", "first-order-gaussian-continuous"])
    if completed.returncode != 0:
        return []
    evaluation = json.loads(completed.stdout)["evaluation"]
    if evaluation.get("fisher") is None:
        return []
    labels = evaluation["layout"]["parameters"]
    fisher = np.array(evaluation["fisher"]["values"])
    values, vectors = np.linalg.eigh(fisher)
    qualified = [i for i in range(len(values)) if values[i] > 1e-10 * values[-1]]
    sm = model["scientific_model"]
    params = {p["id"]: p for p in sm["parameters"]}
    omega = np.array(sm["random_effects"][0]["covariance"])
    lower = np.linalg.cholesky(omega)
    q = omega.shape[0]

    def theta_of():
        out = []
        for label in labels:
            if label.startswith("omega_log_cholesky_"):
                a, b = (int(x) for x in label.rsplit("_", 2)[-2:])
                out.append(math.log(lower[a, b]) if a == b else lower[a, b])
            elif label.startswith("log_"):
                out.append(math.log(params[label[4:]]["value"]))
            else:
                out.append(params[label]["value"])
        return np.array(out)

    def start_of(theta, name):
        values_out = {p["id"]: p["value"] for p in sm["parameters"]}
        lower_out = np.zeros((q, q))
        for label, x in zip(labels, theta):
            if label.startswith("omega_log_cholesky_"):
                a, b = (int(v) for v in label.rsplit("_", 2)[-2:])
                lower_out[a, b] = math.exp(x) if a == b else x
            elif label.startswith("log_"):
                values_out[label[4:]] = math.exp(x)
            else:
                values_out[label] = float(x)
        return {"id": name, "kind": "eigen", "parameters": values_out,
                "covariance": (lower_out @ lower_out.T).tolist()}

    theta = theta_of()
    out = []
    for which, index in (("weakest", qualified[0]), ("strongest", qualified[-1])):
        lam = values[index]
        for distance in protocol["eigen_distances"]:
            for sign in (1, -1):
                name = f"eigen_{which}_d{distance}_{'+' if sign > 0 else '-'}"
                with np.errstate(all="ignore"):
                    start = start_of(theta + sign * distance * vectors[:, index] / math.sqrt(lam), name)
                    cov = np.array(start["covariance"])
                    finite = all(math.isfinite(v) for v in start["parameters"].values()) and np.isfinite(cov).all()
                    try:
                        np.linalg.cholesky(cov)
                        factors = finite
                    except np.linalg.LinAlgError:
                        factors = False
                if finite and factors:
                    out.append(start)
                else:
                    skipped.append({"start": name, "reason": "not finite" if not finite else "covariance does not factor"})
    return out


def outcome_of(arm, completed, wall, reference):
    row = {"arm": arm, "wall_seconds": wall}
    if completed is None:
        row.update(status="not_run", reason="not run")
        return row
    if completed.returncode != 0:
        row.update(status="failed", error=(completed.stderr or completed.stdout).strip()[-400:])
        return row
    result = json.loads(completed.stdout)
    if result.get("schema_version") == "mantra.fit-pipeline-result/v1alpha1":
        final = result["stages"][-1]
        initializer = result["stages"][-2] if len(result["stages"]) > 1 else None
        if initializer is not None:
            outcome = initializer["outcome"]
            if outcome["kind"] == "ran":
                header = outcome["result"]["header"]
                row["initializer"] = {"converged": header["converged"], "terminal_reason": header["terminal_reason"],
                                      "iterations": header["cost"]["iterations"],
                                      "objective_evaluations": header["cost"]["objective_evaluations"]}
            else:
                row["initializer"] = {"outcome": outcome["kind"]}
        if final["outcome"]["kind"] != "ran":
            row.update(status="final_stage_" + final["outcome"]["kind"],
                       reason=final["outcome"].get("reason") or final["outcome"].get("message"))
            return row
        fit = final["outcome"]["result"]["payload"]["result"]
    else:
        fit = result
    audit = fit.get("conditional_hessian_audit") or {}
    flagged = len(audit.get("flagged", []))
    objective = fit["objective"]
    converged = bool(fit["converged"]) and fit["population_evaluation"]["objective_name"] == "LaplaceContinuous"
    gap = objective - reference if math.isfinite(objective) and reference is not None else None
    row.update(status="ran", converged=converged, objective=objective, reference_gap=gap,
               conditional_hessian_flagged=flagged, final_iterations=len(fit["iterations"]),
               failed_subjects=fit["population_evaluation"]["failed_subjects"])
    return row


def run_one(cli, work, fixture, start, arm, protocol, labels, model, reference):
    run_dir = work / fixture / start["id"] / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.json"
    model_path.write_bytes(json.dumps(start_package(model, start)).encode())
    events = work / fixture / "events.json"
    if arm == "multistart_laplace":
        request = run_dir / "search.json"
        request.write_bytes(json.dumps(multistart_request(protocol, labels, model)).encode())
        args = ["fit", str(model_path), str(events), "--optimizer", "multistart", "--no-uncertainty",
                "--max-iterations", str(protocol["budgets"]["final_stage_iterations"]), "--search-request", str(request)]
    else:
        request = run_dir / "pipeline.json"
        request.write_bytes(json.dumps(pipeline(protocol, arm)).encode())
        args = ["fit-pipeline", str(model_path), str(events), str(request), "--no-uncertainty"]
    completed, wall = run_cli(cli, args)
    return {"fixture": fixture, "start": start["id"], "start_kind": start["kind"],
            **outcome_of(arm, completed, wall, reference)}


def wilson(successes, n, z=1.96):
    if n == 0:
        return [None, None]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def recovered(row, tolerance):
    return (row.get("status") == "ran" and row["converged"] and row["conditional_hessian_flagged"] == 0
            and row["reference_gap"] is not None and abs(row["reference_gap"]) <= tolerance)


def paired_difference(pairs):
    """Newcombe's hybrid score interval (his method 10) for the difference of two paired
    proportions, `pairs` a list of (treated recovered, control recovered)."""
    n = len(pairs)
    if n == 0:
        return None, [None, None]
    a = sum(1 for x, y in pairs if x and y)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    denominator = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(denominator) if denominator > 0 else 0.0
    delta = p1 - p2
    low = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    high = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return delta, [low, high]


def decide(rows, protocol, treated="fo_fisher_trust_region", control="direct_laplace"):
    """The frozen decision rule of `PROTOCOL.md`, applied to `rows` (the held-out phase only)."""
    t = protocol["thresholds"]
    tolerance = t["reference_basin_nats"]
    by = {(r["fixture"], r["start"], r["arm"]): r for r in rows}
    starts = sorted({(r["fixture"], r["start"], r["start_kind"]) for r in rows})

    def pairs(kinds):
        return [(recovered(by[(f, s, treated)], tolerance), recovered(by[(f, s, control)], tolerance))
                for f, s, k in starts if k in kinds]

    improvement, improvement_interval = paired_difference(pairs({"adverse"}))
    noninferiority, noninferiority_interval = paired_difference(pairs({"ordinary", "eigen"}))

    def walls(arm):
        return [by[(f, s, arm)]["wall_seconds"] for f, s, _ in starts]

    ratios = sorted(x / y for x, y in zip(walls(treated), walls(control)) if y > 0)
    median_ratio = ratios[len(ratios) // 2] if ratios else None
    p90_ratio = ratios[min(len(ratios) - 1, int(0.9 * len(ratios)))] if ratios else None
    shared = [abs(by[(f, s, treated)]["objective"] - by[(f, s, control)]["objective"])
              for f, s, _ in starts
              if recovered(by[(f, s, treated)], tolerance) and recovered(by[(f, s, control)], tolerance)]
    margin = max(shared) if shared else 0.0
    criteria = {
        "improvement": improvement is not None and improvement >= t["minimum_adverse_recovery_improvement"]
                       and improvement_interval[0] > 0.0,
        "noninferiority": noninferiority is not None
                          and noninferiority_interval[0] > -t["ordinary_start_noninferiority_margin"],
        "median_cost": median_ratio is not None and median_ratio <= t["maximum_median_total_cost_ratio"],
        "p90_cost": p90_ratio is not None and p90_ratio <= t["maximum_p90_total_cost_ratio"],
        "common_target": margin <= t["common_target_objective_margin_nats"],
    }
    # Unresolved: the point estimate clears the improvement but its interval does not exclude zero.
    if all(criteria.values()):
        verdict = "recommended"
    elif (improvement is not None and improvement >= t["minimum_adverse_recovery_improvement"]
          and not criteria["improvement"]):
        verdict = "unresolved"
    else:
        verdict = "not_recommended"
    return {
        "treated": treated, "control": control,
        "adverse_improvement": improvement, "adverse_improvement_interval": improvement_interval,
        "ordinary_and_eigen_difference": noninferiority, "ordinary_and_eigen_interval": noninferiority_interval,
        "median_cost_ratio": median_ratio, "p90_cost_ratio": p90_ratio,
        "largest_common_target_objective_difference": margin,
        "criteria": criteria, "verdict": verdict,
    }


def summarize(rows, protocol):
    tolerance = protocol["thresholds"]["reference_basin_nats"] or protocol["pilot_reference_basin_nats"]
    summary = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        for kind in ("ordinary", "adverse", "eigen"):
            subset = [r for r in mine if r["start_kind"] == kind]
            if not subset:
                continue
            recovered = sum(1 for r in subset if r.get("status") == "ran" and r["converged"]
                            and r["conditional_hessian_flagged"] == 0
                            and r["reference_gap"] is not None and abs(r["reference_gap"]) <= tolerance)
            walls = sorted(r["wall_seconds"] for r in subset if r.get("status") != "not_run")
            summary.setdefault(arm, {})[kind] = {
                "planned": len(subset),
                "recovered": recovered,
                "recovered_interval": wilson(recovered, len(subset)),
                "failed": sum(1 for r in subset if r.get("status") not in ("ran", "not_run")),
                "not_run": sum(1 for r in subset if r.get("status") == "not_run"),
                "median_wall_seconds": walls[len(walls) // 2] if walls else None,
                "p90_wall_seconds": walls[min(len(walls) - 1, int(0.9 * len(walls)))] if walls else None,
            }
    return {"reference_basin_nats_used": tolerance, "arms": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--phase", required=True, choices=["smoke", "pilot", "held_out"])
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/first_order_recovery"
    protocol = load(layer / "protocol.json")
    if args.phase == "held_out":
        if not protocol.get("frozen") or protocol.get("frozen_digest") != protocol_digest(protocol):
            raise SystemExit("the held-out phase runs only under a frozen protocol whose recorded digest is its own "
                             "(validation/first_order_recovery/protocol.json)")
    phase = protocol["phases"][args.phase]
    split = phase["split"]
    cli = root / "target/release/mantra"
    subprocess.run([sys.executable, str(HERE / "first_order_recovery_fixtures.py"), str(root)], check=True)
    rows, references, skipped_starts = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="mantra-fo-recovery-") as tmp:
        work = Path(tmp)
        tasks = []
        for fixture in phase["fixtures"]:
            base = layer / "fixtures" / split
            model = load(base / f"{fixture}.model.json")
            (work / fixture).mkdir(parents=True, exist_ok=True)
            events = work / fixture / "events.json"
            events.write_bytes((base / f"{fixture}.events.json").read_bytes())
            evaluation, _ = run_cli(cli, ["evaluate-population", str(base / f"{fixture}.model.json"), str(events),
                                          "--population-objective", "first-order-gaussian-continuous"])
            labels = fixed_labels(json.loads(evaluation.stdout)["evaluation"])
            reference, _ = run_cli(cli, ["fit", str(base / f"{fixture}.model.json"), str(events), "--no-uncertainty",
                                         "--max-iterations", str(4 * protocol["budgets"]["final_stage_iterations"])])
            ref = json.loads(reference.stdout) if reference.returncode == 0 else None
            references[fixture] = {"objective": ref["objective"] if ref else None,
                                   "converged": ref["converged"] if ref else False}
            starts = load(base / f"{fixture}.starts.json")["starts"]
            starts = [s for s in starts if s["kind"] == "ordinary" or s["id"] in phase.get("adverse_starts", [s["id"]])]
            if phase.get("eigen_starts", True):
                skipped = []
                starts += eigen_starts(cli, base / f"{fixture}.model.json", events, model, protocol, skipped)
                if skipped:
                    skipped_starts[fixture] = skipped
            if "max_starts" in phase:
                starts = starts[: phase["max_starts"]]
            for start in starts:
                for arm in ARMS:
                    tasks.append((fixture, start, arm, labels, model, references[fixture]["objective"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_one, cli, work, f, s, a, protocol, labels, m, r) for f, s, a, labels, m, r in tasks]
            rows = [f.result() for f in futures]
    rows.sort(key=lambda r: (r["fixture"], r["start"], ARMS.index(r["arm"])))
    report = {"phase": args.phase, "split": split, "protocol_frozen": bool(protocol.get("frozen")),
              "references": references, "skipped_starts": skipped_starts, "runs": rows, "summary": summarize(rows, protocol)}
    if args.phase == "held_out":
        report["decision"] = decide(rows, protocol)
        report["iterative_two_stage_decisions"] = [decide(rows, protocol, treated=arm) for arm in ITS_ARMS]
    if args.phase != "smoke":
        sys.path.insert(0, str(HERE))
        import evidence_provenance  # noqa: E402
        evidence_provenance.stamp(report, root)
    stem = {"smoke": "ablation", "pilot": "pilot", "held_out": "held_out"}[args.phase]
    mode = "smoke" if args.phase == "smoke" else "full"
    path = evidence_tier.report_path(layer / "reports", stem, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    figure(report, layer, mode, "recovery" if args.phase == "smoke" else f"recovery_{args.phase}")
    print(f"wrote {path.relative_to(root)}: {len(rows)} runs")


def figure(report, layer, mode, stem):
    """The recovered fraction of every arm, by start kind, with its Wilson interval."""
    import matplotlib.pyplot as plt
    import dashboard_style as style

    style.use()
    arms = [a for a in ARMS if a in report["summary"]["arms"]]
    kinds = [k for k in ("ordinary", "adverse", "eigen")
             if any(k in report["summary"]["arms"][a] for a in arms)]
    colors = (style.TEAL, style.ORANGE, style.PURPLE)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.8 / max(1, len(kinds))
    for k, kind in enumerate(kinds):
        xs, ys, low, high = [], [], [], []
        for i, arm in enumerate(arms):
            entry = report["summary"]["arms"][arm].get(kind)
            if not entry or entry["planned"] == 0:
                continue
            fraction = entry["recovered"] / entry["planned"]
            lo, hi = entry["recovered_interval"]
            xs.append(i + (k - (len(kinds) - 1) / 2) * width)
            ys.append(fraction)
            low.append(fraction - lo)
            high.append(hi - fraction)
        ax.bar(xs, ys, width, yerr=[low, high], capsize=2, label=kind, color=colors[k % len(colors)],
               ecolor=style.TEXT_MUTED)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=25, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("final Laplace fit recovered")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = evidence_tier.asset_path(layer / "assets", stem, "png", mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
