#!/usr/bin/env python3
"""Where the Laplace information can stand for the exact marginal's (issue #53), analysed from the
matrices `crates/mantra-fit/examples/laplace_information.rs` writes.

    python3 validation/scripts/laplace_information_evidence.py [ROOT] --mode smoke|full [--phase pilot]

Writes `reports/study[_smoke].json`, or `reports/pilot.json` with `--phase pilot`. The matrices
are the runner's; every comparison is this script's own linear algebra. For each cell:

- **observed**: at the Laplace fit and at the truth, the Laplace Hessian against the exact
  marginal's. A fit that failed or did not converge, and a pair of matrices with different
  inertia, count as an infinite factor; a reference that is incomplete, singular or unresolved,
  or indefinite as the Laplace Hessian is, is counted apart and decides nothing about Laplace;
- **expected**: the mean outer product of the per-subject scores at the truth, each side over the
  same simulated subjects, with a delete-one-batch jackknife; the exact score's mean against zero;
  and the bias the Laplace score's mean implies;
- **metric**: the fitter's expected-information metric at the truth against the exact one;
- **direction**: the natural-gradient step each side takes at the truth;
- **endpoints**: the exact information of each endpoint's records alone and the remainder;
- **controls**: the conditional-only Hessian, the second oracle, the CLI's own section.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import laplace_information_common as common  # noqa: E402

SIZES = ("subjects", "replicates", "expected_subjects", "expected_batches")


def runner_cells(protocol, tier):
    """The runner's input: the tier's cells with its seed and sizes. A cell's seed follows its
    place in the protocol, so a tier that takes fewer cells draws the same ones."""
    sizes = protocol["tiers"][tier]
    cells = []
    for index, (name, cell) in enumerate(protocol["cells"].items()):
        if name in sizes.get("cells", protocol["cells"]):
            body = {k: v for k, v in cell.items() if k != "regime"}
            cells.append({**body, "id": name, "seed": 100 * sizes["seed"] + index,
                          "start_factor": protocol["start_factor"], **{k: sizes[k] for k in SIZES}})
    return cells


def run(root, cells, threads=None):
    with tempfile.TemporaryDirectory() as directory:
        given, made = Path(directory) / "cells.json", Path(directory) / "runs.json"
        given.write_bytes(json.dumps(cells).encode())
        command = [str(root / "target/release/examples/laplace_information"), str(given), str(made)]
        if threads is not None:
            command += ["--threads", str(threads)]
        subprocess.run(command, cwd=root, check=True)
        return made.read_bytes()


def summary(values):
    """Median and range of the finite values."""
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    return {"n": len(values), "min": float(min(values)), "median": float(np.median(values)),
            "max": float(max(values))}


def exact_information(point):
    """The oracle's matrix and the one it is checked against: the grid of twice the nodes and the
    coarser one, or two importance samples' mean and the first of them."""
    exact = point["exact"]
    if not exact:
        return None, None
    first, second = (np.array(exact[k], dtype=float) for k in ("information", "check"))
    return ((first + second) / 2 if exact["variance"] else second), first


def point_comparison(point, limits):
    laplace = point["laplace"]
    reference, check = exact_information(point)
    hessian = laplace.get("hessian")
    if laplace.get("failed_subjects") or laplace.get("unconverged_subjects"):
        hessian = None
    return common.compare(hessian, reference, check, limits)


def observed(replicates, where, limits):
    """The comparison over a cell's replicates at `where`, every replicate under one outcome."""
    outcomes, factors, compared = {}, [], []
    for replicate in replicates:
        fit = replicate["fit"]
        if where == "fitted" and "error" in fit:
            outcome = {"outcome": "fit_failed"}
        elif where == "fitted" and not fit["converged"]:
            outcome = {"outcome": "fit_not_converged"}
        else:
            outcome = point_comparison(replicate[where], limits)
        outcomes[outcome["outcome"]] = outcomes.get(outcome["outcome"], 0) + 1
        if outcome["outcome"] == "compared":
            compared.append(outcome)
            factors.append(outcome["factor"])
        elif not outcome["outcome"].startswith("reference"):
            factors.append(math.inf)
    result = {"planned": len(replicates), "outcomes": dict(sorted(outcomes.items()))}
    if compared:
        ratios = np.array([c["standard_error_ratios"] for c in compared])
        result.update({
            "factors": [c["factor"] for c in compared],
            "factor": summary([c["factor"] for c in compared]),
            "smallest_relative_eigenvalue": summary([c["relative_eigenvalues"][0] for c in compared]),
            "largest_relative_eigenvalue": summary([c["relative_eigenvalues"][-1] for c in compared]),
            "weakest_direction_angle": summary([c["weakest_direction_angle"] for c in compared]),
            "standard_error_ratio": [summary(list(column)) for column in ratios.T],
            "reference_resolution": summary([c["reference_resolution"] for c in compared]),
        })
    decided = len(factors)
    if len(replicates) - decided > limits["undecided_share"] * len(replicates):
        result["class"] = "inconclusive"
    else:
        quantile = common.upper_quantile(factors, limits["replicate_quantile"])
        result["class"] = common.classify(quantile, limits)
        result["quantile_factor"] = quantile if math.isfinite(quantile) else None
    return result


def displacement(replicates):
    """How far the exact maximum is from the Laplace estimate, one exact Newton step in exact
    standard errors, over the fits whose exact information is positive definite."""
    found = []
    for replicate in replicates:
        point = replicate.get("fitted")
        if not point or not point["exact"] or not replicate["fit"]["converged"]:
            continue
        information = common.symmetric(exact_information(point)[0])
        if information is None or np.linalg.eigvalsh(information)[0] <= 0:
            continue
        covariance = np.linalg.inv(information)
        step = covariance @ np.array(point["exact"]["score"], dtype=float)
        found.append(float(np.abs(step / np.sqrt(np.diag(covariance))).max()))
    return summary(found)


def expected(cell, batches, limits):
    """Both sides' mean score outer products over the same subjects. Its Monte Carlo error is
    paired: a subject's two scores come from one data set."""
    failed = [b["error"] for b in batches if "error" in b]
    planned = sum(b["subjects"] for b in batches)
    batches = [b for b in batches if "error" not in b]
    used = sum(b["used"] for b in batches)
    result = {"planned_subjects": planned, "used_subjects": used, "failed_batches": len(failed)}
    if failed or used < planned:
        return {**result, "class": "inconclusive"}

    def moments(side, chosen):
        n = sum(b["used"] for b in chosen)
        return (sum(np.array(b[side]["score"], dtype=float) for b in chosen) / n,
                sum(np.array(b[side]["product"], dtype=float) for b in chosen) / n)

    def statistics(chosen):
        (ls, lp), (es, ep) = moments("laplace", chosen), moments("exact", chosen)
        values = common.relative((lp + lp.T) / 2, (ep + ep.T) / 2)[0]
        # The exact score's mean is zero, so its sample mean is the paired difference's noise.
        bias = np.linalg.solve(ep, ls - es)
        per_subject = bias / np.sqrt(np.diag(np.linalg.inv(ep)))
        return np.concatenate([[values[0], values[-1]], per_subject]), values, ep

    whole, values, product = statistics(batches)
    count = len(batches)
    left = np.array([statistics(batches[:i] + batches[i + 1:])[0] for i in range(count)])
    error = np.sqrt((count - 1) / count * ((left - left.mean(axis=0)) ** 2).sum(axis=0))
    means = np.array([np.array(b["exact"]["score"], dtype=float) / b["used"] for b in batches])
    score_t = means.mean(axis=0) / (means.std(axis=0, ddof=1) / math.sqrt(count))
    size = math.sqrt(cell["subjects"])
    largest = common.factor(values)
    return {
        **result, "relative_eigenvalues": [float(v) for v in values],
        "smallest": {"value": float(whole[0]), "error": float(error[0])},
        "largest": {"value": float(whole[1]), "error": float(error[1])},
        "factor": largest, "class": common.classify(largest, limits),
        "exact_score_t": [float(v) for v in score_t],
        # In standard errors of a data set of the cell's size.
        "bias": [{"value": float(size * v), "error": float(size * e)}
                 for v, e in zip(whole[2:], error[2:])],
        "exact_product": product.tolist(),
        "left_out_products": [moments("exact", batches[:i] + batches[i + 1:])[1].tolist()
                              for i in range(count)],
        "laplace_product": moments("laplace", batches)[1].tolist(),
    }


def metric(cell, replicates, expectation):
    """The fitter's metric at the truth over the cell's data sets, against the exact expected
    information of as many subjects, whose simulation error is a delete-one-batch jackknife of
    the mean metric's comparison."""
    if "exact_product" not in expectation:
        return None
    reference = cell["subjects"] * np.array(expectation["exact_product"])
    low, high, kept, failed = [], [], [], 0
    for replicate in replicates:
        point = replicate["truth"]
        values = common.symmetric(point["metric"].get("values"))
        if values is None:
            failed += 1
            continue
        found = common.relative(values, reference)[0]
        low.append(float(found[0]))
        high.append(float(found[-1]))
        kept.append(values)
    if not kept:
        return {"failed": failed, "smallest": None, "largest": None}
    mean = sum(kept) / len(kept)

    def against(product):
        exact = cell["subjects"] * np.array(product)
        ratios = np.sqrt(np.diag(np.linalg.inv(mean)) / np.diag(np.linalg.inv(exact)))
        return np.concatenate([common.relative(mean, exact)[0][[0, -1]], ratios])

    whole = against(expectation["exact_product"])
    left = np.array([against(p) for p in expectation["left_out_products"]])
    error = np.sqrt((len(left) - 1) / len(left) * ((left - left.mean(axis=0)) ** 2).sum(axis=0))
    entries = [{"value": float(v), "error": float(e)} for v, e in zip(whole, error)]
    return {"failed": failed, "smallest": summary(low), "largest": summary(high),
            "mean_smallest": entries[0], "mean_largest": entries[1],
            "standard_error_ratio": entries[2:]}


def direction(cell, replicates, expectation):
    """The natural-gradient step at the truth: Laplace's score through Laplace's expected
    information against the exact score through the exact one. The angle is in the exact metric;
    the ratio is of the exact objective's first-order decrease along a step of unit length."""
    if "exact_product" not in expectation:
        return None
    exact, laplace = (np.array(expectation[k]) for k in ("exact_product", "laplace_product"))
    angles, decreases = [], []
    for replicate in replicates:
        point = replicate["truth"]
        if not point["exact"] or "gradient" not in point["laplace"]:
            continue
        score = np.array(point["exact"]["score"], dtype=float)
        if not np.isfinite(score).all():
            continue
        own = np.linalg.solve(laplace, -np.array(point["laplace"]["gradient"], dtype=float))
        best = np.linalg.solve(exact, score)
        lengths = [math.sqrt(v @ exact @ v) for v in (own, best)]
        cosine = float(own @ exact @ best) / (lengths[0] * lengths[1])
        angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
        decreases.append(float((own @ score) / lengths[0] / ((best @ score) / lengths[1])))
    return {"angle": summary(angles), "decrease_ratio": summary(decreases)}


def conditional_only(replicates, limits):
    """The negative control: the Hessian without the log-determinant term, at the fits whose
    Laplace comparison stands. Told apart: ten times the reference's resolution from the exact
    information; farther: at a larger factor than the Laplace Hessian's own."""
    told_apart, farther, total, factors = 0, 0, 0, []
    for replicate in replicates:
        if "fitted" not in replicate or not replicate["fit"]["converged"]:
            continue
        point = replicate["fitted"]
        own = point_comparison(point, limits)
        if own["outcome"] != "compared":
            continue
        total += 1
        values = common.relative(common.symmetric(point["laplace"]["conditional_only"]),
                                 common.symmetric(exact_information(point)[0]))[0]
        size = common.factor(values)
        factors.append(size)
        distance = max(abs(values[-1] - 1.0), abs(values[0] - 1.0))
        told_apart += bool(distance > 10.0 * own["reference_resolution"])
        farther += size > own["factor"]
    return {"compared": total, "told_apart": told_apart, "farther": farther, "factor": summary(factors),
            "not_positive_definite": sum(math.isinf(f) for f in factors)}


def endpoints(replicates, limits):
    """Each endpoint's records alone, and what the whole has beyond their sum, as shares of the
    whole: the trace of each in the whole's own metric over its dimension."""
    shares = {"parent": [], "metabolite": [], "remainder": []}
    laplace = {"parent": [], "metabolite": [], "remainder": []}
    skipped = 0
    for replicate in replicates:
        if point_comparison(replicate.get("fitted") or {"laplace": {}, "exact": None},
                            limits)["outcome"] != "compared":
            skipped += 1
            continue
        alone = replicate["endpoints_alone"]
        points = [replicate["fitted"], *alone]
        exact = [common.symmetric(exact_information(p)[0]) for p in points]
        own = [common.symmetric(p["laplace"].get("hessian")) for p in points]
        if any(m is None for m in exact + own):
            skipped += 1
            continue
        inverse = np.linalg.inv(exact[0])
        for parts, into in ((exact, shares), (own, laplace)):
            split = {"parent": parts[1], "metabolite": parts[2],
                     "remainder": parts[0] - parts[1] - parts[2]}
            for name, matrix in split.items():
                into[name].append(float(np.trace(inverse @ matrix)) / len(inverse))
    return {"skipped": skipped, "exact": {k: summary(v) for k, v in shares.items()},
            "laplace": {k: summary(v) for k, v in laplace.items()}}


def adequacy(replicates, limits):
    """What `mantra laplace-adequacy` predicts per subject at the fit, beside the factor found
    there, so the script can ask whether the one says anything of the other."""
    rows = []
    for replicate in replicates:
        found = replicate.get("adequacy")
        if not found or "error" in found or not replicate["fit"]["converged"]:
            continue
        own = point_comparison(replicate["fitted"], limits)
        if own["outcome"] == "compared":
            gains = [abs(g) for g in found["predicted_log_marginal_gains"] if g is not None]
            rows.append({"factor": own["factor"], "mean_absolute_gain": float(np.mean(gains)),
                         "largest_absolute_gain": float(max(gains)),
                         "smallest_prior_whitened_eigenvalue":
                             found["smallest_prior_whitened_eigenvalue"]})
    return rows


def controls(replicate, limits):
    """The second oracle and the command's own section, at the first replicate's fit."""
    result = {}
    point = replicate.get("fitted")
    if not point or not point["exact"]:
        return result
    exact = exact_information(point)[0]
    second = replicate.get("importance")
    if second and second["information"]:
        error = np.sqrt(np.array(second["variance"], dtype=float))
        difference = np.abs(np.array(second["information"], dtype=float) - exact)
        result["importance_against_quadrature"] = {
            "largest_z": float((difference / error).max()),
            "largest_relative_eigenvalue_error": float(np.abs(common.relative(
                common.symmetric(second["information"]), common.symmetric(exact))[0] - 1.0).max()),
        }
    section = replicate.get("section")
    if section:
        result["section_outcome"] = section.get("outcome", "error")
        if result["section_outcome"] == "compared":
            own = point_comparison(point, limits)
            mine = sorted(own.get("relative_eigenvalues", []))
            theirs = sorted(section["relative_eigenvalues"])
            result["section_against_oracle"] = (
                float(np.abs(np.array(mine) / np.array(theirs) - 1.0).max()) if mine else None)
    return result


def analyse(protocol, cells, runs):
    limits = protocol["limits"]
    report = {}
    for cell, run_of in zip(cells, runs):
        replicates = run_of["replicates"]
        expectation = expected(cell, run_of["expected"], limits)
        records = sum(r["records"] for r in replicates)
        laplace = replicates[0]["truth"]["laplace"]
        report[cell["id"]] = {
            "regime": protocol["cells"][cell["id"]]["regime"],
            "subjects": cell["subjects"], "parameters": laplace.get("names"),
            "censored_share": sum(r["censored_records"] for r in replicates) / records,
            "converged_fits": sum(bool(r["fit"].get("converged")) for r in replicates),
            "fitted": observed(replicates, "fitted", limits),
            "truth": observed(replicates, "truth", limits),
            "displacement": displacement(replicates),
            "metric": metric(cell, replicates, expectation),
            "direction": direction(cell, replicates, expectation),
            "conditional_only": conditional_only(replicates, limits),
            "adequacy": adequacy(replicates, limits),
            "controls": controls(replicates[0], limits),
            "expected": {k: v for k, v in expectation.items() if not k.endswith(("_product", "_products"))},
        }
        if "endpoints_alone" in replicates[0]:
            report[cell["id"]]["endpoints"] = endpoints(replicates, limits)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--phase", choices=["pilot"])
    args = parser.parse_args()
    root = Path(args.root).resolve()
    directory = root / "validation/laplace_information"
    protocol = common.load_protocol(directory)
    tier = args.phase or args.mode
    if tier == "full":
        common.require_frozen(protocol)
    cells = runner_cells(protocol, tier)
    report = {"schema": "mantra.laplace-information-study/v1alpha1", "issue": 53, "tier": tier,
              "protocol_digest": common.protocol_digest(protocol),
              "sizes": protocol["tiers"][tier]}
    report["cells"] = analyse(protocol, cells, json.loads(run(root, cells)))
    # The runner's bytes do not depend on its threads: two small cells, both oracles.
    small = [{**c, "subjects": 4, "replicates": 2, "expected_subjects": 8, "expected_batches": 2,
              "oracle": c["oracle"] if "quadrature" in c["oracle"]
              else {"importance": {"draws": 1000, "expected_draws": 200}}}
             for c in runner_cells({**protocol, "tiers": {"t": {
                 **protocol["tiers"]["smoke"], "cells": ["blq60", "iov3"]}}}, "t")]
    one = run(root, small, 1)
    report["thread_invariant"] = all(run(root, small, n) == one for n in (2, 8))
    evidence_provenance.stamp(report, root)
    reports = directory / "reports"
    reports.mkdir(exist_ok=True)
    common.write_json(evidence_tier.report_path(reports, "pilot" if args.phase else "study",
                                                args.mode), report)


if __name__ == "__main__":
    main()
