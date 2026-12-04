#!/usr/bin/env python3
"""Issue #227, a comparator: the symbolic regression network of Wahlquist, Sundell and Soltesz
(J Pharmacokinet Pharmacodyn 2024;51:155-167), re-implemented in NumPy for one pharmacokinetic
parameter. This is a re-implementation from the paper's description, not the authors' Julia
code, and it is run on this study's simulated populations, not on their propofol data.

What is kept from the paper: the three-layer network whose activation functions are base
expressions (`z1`, `z2 z3`, `|z4|^z5`; then `z1`, `z2 z3`, `z4 / (z5 + 1)`; then `|z|`),
covariates scaled to [0, 1], a deterministic model with no random effect, the loss (the mean
over individuals of the median absolute logarithmic error of the predicted concentrations),
training by ADAM, pruning by the salience `gamma^2 H` of each parameter (ten at first, then one
at a time, down to twelve), and the best of several initializations.

What differs, and is declared: the structural model is this study's one-compartment bolus, with
the network on clearance and one trained volume; the gradient and the Hessian diagonal are
central finite differences, not automatic differentiation; training runs a fixed number of ADAM
steps per stage; with two covariates the covariate-pruning stage has nothing to remove; and four
initializations are run, not eight.

Each replicate is the `realistic` cell's population of `sindy_effect_evidence.py` (the same
seed, so the same data and cross-fitting folds). The pruned network is then written as an
expression and refitted under `LaplaceContinuous` beside the study's entries, as the paper
proposes for a second step. Writes `reports/srnet[_smoke].json`.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import sindy_effect_population as population  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    LAYER, REFIT_REQUEST_SCHEMA, ROOT, function_error, read_json, run, write_json)
from sindy_effect_evidence import SEED, SETTINGS  # noqa: E402

SCALE = {"WT": 160.0, "CRCL": 180.0}
SHAPES = [(5, 2), (5,), (5, 3), (5,), (3,), (1,)]   # W1, b1, W2, b2, w3, b3
SIZES = [int(np.prod(s)) for s in SHAPES]
FINAL_PARAMETERS, FIRST_PRUNE = 12, 10


def unpack(gamma):
    parts, start = [], 0
    for shape, size in zip(SHAPES, SIZES):
        parts.append(gamma[start:start + size].reshape(shape))
        start += size
    return parts


def network(gamma, x):
    """The pharmacokinetic parameter at covariates `x` (rows are individuals)."""
    w1, b1, w2, b2, w3, b3 = unpack(gamma)
    z = x @ w1.T + b1
    g1 = np.column_stack([z[:, 0], z[:, 1] * z[:, 2], np.abs(z[:, 3]) ** z[:, 4]])
    z = g1 @ w2.T + b2
    g2 = np.column_stack([z[:, 0], z[:, 1] * z[:, 2], z[:, 3] / (z[:, 4] + 1.0)])
    return np.abs(g2 @ w3 + b3[0])


def loss(theta, mask, data):
    """The mean over individuals of the median absolute logarithmic error."""
    gamma, volume = theta[:-1] * mask, abs(theta[-1])
    clearance = network(gamma, data["x"])
    predicted = population.DOSE / volume * np.exp(-clearance[:, None] / volume * data["t"][None, :])
    with np.errstate(all="ignore"):
        ale = np.abs(np.log(data["y"] / predicted))
    ale = np.where(np.isfinite(ale), ale, 50.0)
    return float(np.mean(np.median(ale, axis=1)))


def gradient(theta, mask, data, step=1e-5):
    out = np.zeros_like(theta)
    free = np.flatnonzero(np.r_[mask, 1.0])
    for k in free:
        shift = np.zeros_like(theta)
        shift[k] = step
        out[k] = (loss(theta + shift, mask, data) - loss(theta - shift, mask, data)) / (2 * step)
    return out


def adam(theta, mask, data, steps, rate=0.01):
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    best, best_loss = theta.copy(), loss(theta, mask, data)
    for k in range(1, steps + 1):
        g = gradient(theta, mask, data)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        theta = theta - rate * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
        value = loss(theta, mask, data)
        if value < best_loss:
            best, best_loss = theta.copy(), value
    return best, best_loss


def salience(theta, mask, data, step=1e-3):
    """`gamma_k^2 H_kk` of each remaining network parameter."""
    centre = loss(theta, mask, data)
    out = np.full(len(mask), np.inf)
    for k in np.flatnonzero(mask):
        shift = np.zeros_like(theta)
        shift[k] = step
        hessian = (loss(theta + shift, mask, data) - 2 * centre + loss(theta - shift, mask, data)) / step ** 2
        out[k] = theta[k] ** 2 * abs(hessian)
    return out


def train(data, seed, settings):
    rng = np.random.default_rng(seed)
    theta = np.r_[rng.normal(0.0, 0.5, sum(SIZES)), population.V]
    theta[sum(SIZES) - 1] = population.CL          # the output bias starts at a typical clearance
    mask = np.ones(sum(SIZES))
    theta, value = adam(theta, mask, data, settings["srnet_steps"])
    remove = FIRST_PRUNE
    while mask.sum() > FINAL_PARAMETERS:
        order = np.argsort(salience(theta, mask, data))
        mask[order[:min(remove, int(mask.sum()) - FINAL_PARAMETERS)]] = 0.0
        remove = 1
        theta, value = adam(theta, mask, data, settings["srnet_prune_steps"])
    theta, value = adam(theta, mask, data, settings["srnet_steps"])
    return theta, mask, value


def affine(weights, bias, names, mask_w, mask_b, ids):
    """`w . x + b` as text, pruned terms left out; `ids` names each kept weight's parameter."""
    terms = [f"{ids[('w', k)]} * {name}" for k, name in enumerate(names) if mask_w[k]]
    if mask_b:
        terms.append(ids[("b",)])
    return "(" + " + ".join(terms) + ")" if terms else "0.0"


def expression(theta, mask):
    """The pruned network as an expression over the covariates, each kept weight a parameter."""
    values = theta[:-1] * mask
    w1, b1, w2, b2, w3, b3 = unpack(values)
    m1, mb1, m2, mb2, m3, mb3 = unpack(mask)
    parameters, counter = [], [0]

    def named(value):
        counter[0] += 1
        parameters.append({"id": f"SR_{counter[0]}", "value": float(value), "domain": "real"})
        return f"SR_{counter[0]}"

    def layer(weights, biases, mw, mb, inputs):
        rows = []
        for j in range(weights.shape[0]):
            ids = {("w", k): named(weights[j, k]) for k in range(weights.shape[1]) if mw[j, k]}
            if mb[j]:
                ids[("b",)] = named(biases[j])
            rows.append(affine(weights[j], biases[j], inputs, mw[j], mb[j], ids))
        return rows

    x = [f"(covariate({name}) / {scale})" for name, scale in SCALE.items()]
    z = layer(w1, b1, m1, mb1, x)
    # A pruned exponent leaves `|z|^0`, which is 1 (as NumPy takes it in training).
    power = "1.0" if z[4] == "0.0" else f"(abs({z[3]}) ^ {z[4]})"
    g1 = [z[0], f"({z[1]} * {z[2]})", power]
    z = layer(w2, b2, m2, mb2, g1)
    g2 = [z[0], f"({z[1]} * {z[2]})", f"({z[3]} / ({z[4]} + 1))"]
    ids = {("w", k): named(w3[k]) for k in range(3) if m3[k]}
    if mb3[0]:
        ids[("b",)] = named(b3[0])
    return f"abs({affine(w3, b3[0], g2, m3, mb3[0], ids)})", parameters


def replicate(index, settings, work):
    seed = SEED + 17 * len("realistic")
    cell = population.cells({"cells": ["realistic"]})["realistic"]
    rng = np.random.default_rng([seed, index])
    events, covariates = population.simulate(cell, rng)
    times = population.RICH
    y = np.array([r["value"] for r in events["records"] if r["kind"] == "observation"]).reshape(-1, len(times))
    data = {"x": np.column_stack([covariates[n] / SCALE[n] for n in SCALE]),
            "t": np.array(times), "y": np.maximum(y, 1e-6)}
    out = {"replicate": index, "status": "completed", "failure": None}
    started = time.perf_counter()
    runs = [train(data, [seed, index, k], settings) for k in range(settings["srnet_restarts"])]
    theta, mask, value = min(runs, key=lambda r: r[2])
    out["seconds_training"] = round(time.perf_counter() - started, 1)
    out["restart_losses"] = [r[2] for r in runs]
    out["loss"] = value
    out["parameters_left"] = int(mask.sum())
    inputs_left = unpack(mask)[0].any(axis=0)
    out["covariates_left"] = [name for name, kept in zip(SCALE, inputs_left) if kept]
    # The function on the study's chart: log clearance against its value at the references.
    reference = np.array([[population.WT_REF / SCALE["WT"], population.CRCL_REF / SCALE["CRCL"]]])
    learned = np.log(network(theta[:-1] * mask, data["x"]) / network(theta[:-1] * mask, reference))
    truth = population.TRUTHS["allometric_hill"]["f"](covariates)
    out["error_vs_truth"] = function_error(learned, truth)
    text, parameters = expression(theta, mask)
    out["expression"] = text

    # The paper's proposed second step: a mixed-effects fit within the found structure, here
    # beside the study's own entries on the same data and folds.
    row = population.replicate(cell, index, settings, work, seed)
    if row["status"] != "completed":
        out["refit"] = {"status": "failed", "failure": f"the study's workflow: {row['failure']}"}
        return out
    folds = settings["folds"]
    write_json(work / "srnet.refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA, "proposals": [], "shape": "held",
        "max_iterations": 300,
        "comparators": [{"kind": "form", "name": "symbolic_regression_network",
                         # The slot multiplies the typical clearance, so the network's output
                         # is written relative to the generating value (a literal, 4 L/h).
                         "expression": f"({text}) / {population.CL}", "parameters": parameters}],
        "held_out": {"folds": folds, "seed": seed + index}, "uncertainty": True})
    result, _ = run(["propose-effect", "refit", work / "teacher.model.json", work / "events.json",
                     work / "proposal.json", work / "srnet.refit.request.json",
                     "--fit", work / "teacher.fit.json", "--threads", settings["threads"],
                     "--output", work / "srnet.refits.json"])
    if result.returncode != 0:
        out["refit"] = {"status": "failed", "failure": result.stderr.strip()[-300:]}
        return out
    entry = read_json(work / "srnet.refits.json")["entries"][0]
    out["refit"] = {"status": entry["status"], "failure": entry["failure"],
                    "objective": entry["objective"], "held_out_score": entry["held_out"]["score"],
                    "held_out_unavailable": entry["held_out"]["unavailable"],
                    "uncertainty_qualified": entry["uncertainty_qualified"]}
    primary = next(s for s in row["proposal"]["solvers"] if s["solver"] == "lasso")
    by_name = {e["name"]: e for e in row["entries"]}
    out["study"] = {name: {"held_out_score": by_name[name]["held_out_score"],
                           "error_vs_truth": by_name[name]["error_vs_truth"]}
                    for name in (f"proposal_{primary['proposal']}", "true_form", "power_both", "teacher")
                    if name in by_name}
    out["study"]["primary"] = f"proposal_{primary['proposal']}"
    return out


SRNET = {"smoke": {"replicates": 1, "srnet_steps": 150, "srnet_prune_steps": 30, "srnet_restarts": 1},
         "full": {"replicates": 5, "srnet_steps": 1500, "srnet_prune_steps": 300, "srnet_restarts": 4}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    settings = {**SETTINGS[args.mode], **SRNET[args.mode]}
    np.seterr(all="ignore")
    rows = []
    with tempfile.TemporaryDirectory(prefix="sindy_effect_srnet_") as scratch:
        for index in range(settings["replicates"]):
            work = Path(scratch) / str(index)
            work.mkdir()
            try:
                rows.append(replicate(index, settings, work))
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                rows.append({"replicate": index, "status": "failed",
                             "failure": f"{type(error).__name__}: {error}"})
            print(f"srnet replicate {index}: {rows[-1]['status']}", flush=True)
    report = {"schema_version": "mantra.effect-discovery-srnet-comparator/v1", "mode": args.mode,
              "method": "re-implementation of Wahlquist, Sundell and Soltesz (2024) in NumPy; "
                        "simulated data; finite-difference gradients",
              "settings": SRNET[args.mode], "final_parameters": FINAL_PARAMETERS, "rows": rows}
    evidence_provenance.stamp(report, ROOT)
    write_json(report_path(LAYER / "reports", "srnet", args.mode), report)


if __name__ == "__main__":
    main()
