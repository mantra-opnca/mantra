#!/usr/bin/env python3
"""The three-track study of programmed networks (issue #447), under `validation/iwsp/protocol.json`.

`folder CODE DIR` writes what a proposer is given. `propose CODE FILE` spends one of its trials and prints
one score or one refusal code. `run --mode smoke|full` replays every committed search, freezes each
arm's function, and scores all of them on fresh cohorts; it runs no agent, only the proposals
committed in `validation/iwsp/agents/`."""

import argparse
import importlib.util
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iwsp_tracks as T  # noqa: E402
from evidence_tier import report_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/iwsp"
AGENTS = STUDY / "agents"
PROTOCOL = json.loads((STUDY / "protocol.json").read_text())
MANTRA = Path(os.environ.get("MANTRA", ROOT / "target/heavy/mantra"))
WORK = Path(os.environ.get("IWSP_WORK", ROOT / "target/iwsp"))
GRID = {
    "A": (np.linspace(0.5, 16, 40), np.linspace(17, 64, 40)),
    "B": (np.linspace(1, 120, 40), np.linspace(125, 400, 40)),
    "C": (np.linspace(45, 100, 40), np.concatenate([np.linspace(35, 44.5, 15),
                                                    np.linspace(101, 130, 25)])),
}


def mantra(*arguments):
    done = subprocess.run([str(MANTRA), *map(str, arguments)], capture_output=True, text=True)
    return done.returncode, done.stderr.strip()


def read(path):
    return json.loads(Path(path).read_text())


def scoring():
    s = PROTOCOL["scoring"]
    return {"schema_version": "mantra.held-out-density-request/v1alpha1", "seed": s["seed"],
            "effect_draws": s["effect_draws"], "proposal": s["proposal"],
            "minimum_effective_sample_size": s["minimum_effective_sample_size"]}


def package_hash(path):
    done = subprocess.run([str(MANTRA), "model", "check", str(path)], capture_output=True,
                          text=True, check=True)
    return json.loads(done.stdout)["package_hash"]


def prepare(track, truth):
    """A cell's inputs, written once: the parent, cohort 0 and the replay request."""
    folder = WORK / f"{track}-{truth}"
    if (folder / "request.json").exists():
        return folder
    data, choice = PROTOCOL["data"], PROTOCOL["selection"]
    parts = T.split(data["train"], data["hidden"])
    T.write(T.TRACKS[track]["parent"](), folder / "parent.json")
    T.write(T.cohort(track, truth, parts, data["search_cohort"]), folder / "events.json")
    spec = T.TRACKS[track]
    T.write({
        "schema_version": "mantra.network-replay-request/v1alpha1",
        "parent_digest": package_hash(folder / "parent.json"),
        "network": T.NETWORK, "call_sites": spec["sites"], "limits": spec["limits"],
        "trials": choice["trials"], "split": parts,
        "fit": {"parameters": spec["fit"], "random_effect_blocks": ["IIV"],
                "max_iterations": PROTOCOL["fit"]["max_iterations"]},
        "scoring": scoring(),
        "selection": {k: choice[k] for k in ("minimum_gain", "tie_margin")},
    }, folder / "request.json")
    return folder


def replay(folder, arm, proposals, visible_only=False, request="request.json"):
    script = folder / f"{arm}.proposals.json"
    T.write({"schema_version": "mantra.network-proposals/v1alpha1", "proposals": proposals}, script)
    out = folder / f"{arm}.report.json"
    code, error = mantra(
        "propose-effect", "replay", folder / "parent.json", folder / "events.json",
        folder / request, script, "--journal", folder / f"{arm}.journal.ndjson",
        "--threads", 1, "--output", out, *(["--visible-only"] if visible_only else []))
    if code:
        raise RuntimeError(f"{folder.name} {arm}: {error[-800:]}")
    return read(out)


# ---- what a proposer sees ---------------------------------------------------------------------
CONTEXT = {
    "A": "Two responses, R1 and R2 (in %), of one drug concentration C at steady state. The parent "
         "says each is proportional to C: response j = E_j * C / (10 mg/L). Training concentrations "
         "run from about 1 to 20 mg/L; the subjects to be predicted later reach about 60 mg/L. There "
         "is no response without drug. E1 and E2 are estimated for every proposal, so only the "
         "shape of each output matters, not its overall size.",
    "B": "A substance moves between two states A and B (amounts in mg) and never leaves: "
         "dA/dt = -V1*Q1 + V2*Q2, dB/dt = +V1*Q1 - V2*Q2. The dose enters A. The parent says "
         "Q1 = A/(50 mg) and Q2 = B/(50 mg). Training doses are 40 to 120 mg, once; the subjects to "
         "be predicted later take 250 mg twice. V1 and V2 are estimated for every proposal, so only "
         "each flux's shape matters. An empty source can give nothing.",
    "H": "One compartment, dosed by mouth and into a vein, loses drug by a linear route and by the "
         "kidney. The renal flux is VR * SATURATION * RENAL_FRACTION; the parent says it is "
         "proportional to the central amount (over 60 mg) and does not depend on renal function. "
         "RENAL is a renal function in mL/min, from 15 to 130, that steps once in each subject. "
         "Training doses are 60 to 120 mg; the subjects to be predicted later take 300 mg. VR is "
         "estimated for every proposal. An empty compartment can lose nothing.",
    "C": "Clearance is CL * EFFECT(WT) * exp(eta). The parent says EFFECT is 1: body weight does "
         "not matter. Training weights run from 45 to 100 kg; the subjects to be predicted later "
         "from 35 to 130 kg. CL is estimated for every proposal, so only the shape matters. EFFECT "
         "must stay positive.",
}


def view(track, truth):
    """The sanitized view: the component, its wiring, units, limits and budget. No data, no path,
    no subject, no parameter estimate, no name of the cell's truth."""
    choice = PROTOCOL["selection"]
    return {
        "task": T.TRACKS[track]["title"], "context": CONTEXT[track],
        "network": {"id": T.NETWORK,
                    "inputs": [{"id": i, "unit": {"symbol": u}} for i, u, _ in T.UNITS[track]],
                    "outputs": T.OUTPUTS[track]},
        "call_sites": T.calls(track), "limits": T.TRACKS[track]["limits"],
        "budget": choice["trials"],
        "score": f"the summed log predictive density of unseen subjects over the parent's, in nats; "
                 f"at least {choice['minimum_gain']} is needed, and within {choice['tie_margin']} "
                 "of the best the fewest nonzero slots win",
    }


# A proposer is told a code, since a cell's own name says whether there is anything to find.
CELL_CODES = {f"cell-{k:02d}": T.CELLS[i] for k, i in
              enumerate(np.random.default_rng(447).permutation(len(T.CELLS)))}
FORMAT = {
    "id": "a short name, not used before",
    "hypothesis": "one or two sentences: the shape, and why it makes sense",
    "network": {
        "id": "N", "inputs": [{"id": "...", "unit": {"symbol": "..."}, "center": 0.0, "scale": 1.0}],
        "layers": [{"kind": "dense", "width": 1, "activation": "tanh | expit | softplus | identity",
                    "weights": [{"constant": 1.0}], "bias": [{"constant": 0.0}]}],
        "outputs": [{"id": "...", "unit": {"symbol": "1"}, "transform": "identity | positive",
                     "offset": 0.0, "scale": 1.0}]},
    "purposes": [{"layer": 1, "unit": 0, "purpose": "what this unit is for"}],
    "check": {"at": {"INPUT": 1.0}, "expect": {"OUTPUT": 0.76159}},
    "expected_shape": "what the function does at its ends and at its reference",
    "would_refute": "what observation would show it wrong",
    "ablation": "what is lost when each unit is removed",
}
RULES = [
    "Every input and output of the view must be declared, with its id and unit, in the view's order.",
    "Each input is read as (x - center) / scale. Weights are row-major: one row of inputs per unit. "
    "`bias` is optional. The last layer has one unit per output. An output is offset + scale * h, or "
    "offset + scale * softplus(h) where `transform` is `positive`.",
    "`purposes` holds one entry per unit of every layer (layers from 1, units from 0).",
    "`check` states every output at one point where each input is away from its center, worked out by "
    "you from your own network, to 1e-3.",
    "Every weight is a constant you can explain. No table of values, no constant whose origin you "
    "cannot say.",
]


def folder_for(code, where):
    """A proposer's folder: the view, the format and one command. No data, and no path but the
    command's own."""
    track, truth = CELL_CODES[code]
    prepare(track, truth)
    where = Path(where)
    T.write({**view(track, truth), "proposal_format": FORMAT, "rules": RULES}, where / "view.json")
    command = where / "score"
    command.write_bytes((
        "#!/bin/sh\n# ./score PROPOSAL.json : spends one trial and prints its score or its code\n"
        f"MANTRA='{MANTRA}' IWSP_WORK='{WORK}' OPENBLAS_NUM_THREADS=1 exec '{sys.executable}' "
        f"'{Path(__file__).resolve()}' propose {code} \"$1\"\n").encode())
    command.chmod(0o755)


CODES = [("over the limit", "limits"), ("does not parse", "malformed"), ("purpose", "units"),
         ("check", "checks"), ("compile", "does_not_compile")]


def redacted(attempt, left):
    """One number, or one code: never a diagnostic, a subject or an estimate."""
    answer = {"proposal": attempt["proposal"], "status": attempt["status"], "trials_left": left}
    if attempt["gain"] is not None:
        answer["gain"] = round(attempt["gain"], 2)
    elif attempt["status"] == "rejected":
        answer["code"] = next((code for words, code in CODES if words in attempt["reason"]),
                              "not_allowed")
    return answer


def propose(track, truth, path):
    """Spends one trial on the proposal in `path`: `{id, hypothesis, network, purposes, check}`."""
    folder = prepare(track, truth)
    ledger = AGENTS / f"{track}-{truth}.json"
    record = read(ledger) if ledger.exists() else {"cell": [track, truth], "proposals": []}
    if len(record["proposals"]) >= PROTOCOL["selection"]["trials"]:
        return {"status": "budget_spent"}
    given = read(path)
    network, purposes = given["network"], given["purposes"]
    digest = read(folder / "request.json")["parent_digest"]
    entry = {"id": given["id"], "hypothesis": given["hypothesis"], "units": purposes, "edit": {
        "schema_version": "mantra.network-edit/v1alpha1", "base_digest": digest, "action": "insert",
        "network": network, "calls": T.calls(track), "reads": T.READS[track],
        "checks": [{**given["check"], "tolerance": 1e-3}]}}
    if entry["id"] in [p["id"] for p in record["proposals"]]:
        return {"status": "id_already_used"}
    report = replay(folder, "agent", record["proposals"] + [entry], visible_only=True)
    record["proposals"].append(entry)
    answer = redacted(report["attempts"][-1],
                      PROTOCOL["selection"]["trials"] - len(record["proposals"]))
    record.setdefault("answers", []).append(answer)
    record.setdefault("expected", []).append(
        {k: given.get(k) for k in ("expected_shape", "would_refute", "ablation")})
    T.write(record, ledger)
    return answer


# ---- arms -------------------------------------------------------------------------------------
def apply(folder, name, track, network):
    """The parent with `network` in it, by the same checked edit."""
    digest = read(folder / "request.json")["parent_digest"]
    edit, out = folder / f"{name}.edit.json", folder / f"{name}.package.json"
    T.write(T.edit(track, network, digest), edit)
    code, error = mantra("model", "apply-network", folder / "parent.json", "--request", edit,
                         "--output", out)
    if code:
        raise RuntimeError(error[-800:])
    return out


def held(package, free, path):
    model = read(package)["scientific_model"]
    T.write({"schema_version": "mantra.held-parameter-request/v1alpha1",
             "held": [{"kind": "parameter", "id": p["id"]} for p in model["parameters"]
                      if p["id"] not in free]}, path)
    return path


def shape_of(track, arm, model):
    """`(x) -> the curves`, from a fitted package: the arm's equation written out here in NumPy."""
    m = model["scientific_model"]
    p = {q["id"]: q["value"] for q in m["parameters"]}
    if m.get("networks"):
        network = json.loads(json.dumps(m["networks"][0]))
        for layer in network["layers"]:
            for slot in layer["weights"] + (layer.get("bias") or []):
                if "parameter" in slot:
                    slot["constant"] = p[slot["parameter"]]
        f = lambda *x: T.evaluate(network, np.column_stack(x)).T
    if track == "A":
        if m.get("networks"):
            return lambda c: np.stack([p["E1"], p["E2"]])[:, None] * f(c)
        if arm == "simple":
            return lambda c: np.stack([p["E1"] * c / (p["C50_1"] + c), p["E2"] * c / (p["C50_2"] + c)])
        return lambda c: np.stack([p["E1"] * c / 10, p["E2"] * c / 10])
    if track == "B":
        if m.get("networks"):
            # Each flux along its own source with the other state empty.
            return lambda a: np.stack([p["V1"] * f(a, 0 * a)[0], p["V2"] * f(0 * a, a)[1]])
        if arm == "simple":
            return lambda a: np.stack([p["V1"] * a / (p["KM1"] + a), p["V2"] * a / (p["KM2"] + a)])
        return lambda a: np.stack([p["V1"] * a / 50, p["V2"] * a / 50])
    if track == "H":
        levels = [30.0, 60.0, 90.0, 120.0]
        if m.get("networks"):
            return lambda a: np.stack([p["VR"] * np.prod(f(a, 0 * a + r), axis=0) for r in levels])
        if arm == "simple":
            return lambda a: np.stack([p["VR"] * a / (p["KM"] + a) * r / 90 for r in levels])
        return lambda a: np.stack([p["VR"] * a / 60 for _ in levels])
    if m.get("networks"):
        return lambda w: p["CL"] * f(w)
    if arm == "simple":
        return lambda w: (p["CL"] * (w / 70) ** p["POWER"])[None]
    return lambda w: np.full((1, len(w)), p["CL"])


def true_shape(track, truth):
    g = T.TRUTHS[track][truth]
    if track == "A":
        return lambda c: 40.0 * np.stack(g(c / 10))
    if track == "B":
        return lambda a: np.stack([20.0 * g(a / 50, 0 * a)[0], 8.0 * g(0 * a, a / 50)[1]])
    if track == "H":
        return lambda a: np.stack([15.0 * g(a / 60, r) for r in [30.0, 60.0, 90.0, 120.0]])
    return lambda w: 5.0 * np.atleast_2d(g(w))


def grid(track):
    return GRID["B" if track == "H" else track]


def fit_and_score(folder, track, truth, arm, package, free, optimizer, events):
    """One arm on one cohort: its fit on the training subjects, its hidden density by subject, its
    coverage and its curve's error; or the reason there is none."""
    folder.mkdir(parents=True, exist_ok=True)
    result = {"arm": arm, "failure": None}
    limit = PROTOCOL["fit"]["trained_network_max_iterations" if arm == "trained" else
                            "max_iterations"]
    fit = folder / f"{arm}.fit.json"
    started = time.monotonic()
    code, error = mantra("fit", package, events["train"], "--optimizer", optimizer,
                         "--max-iterations", limit, "--no-uncertainty", "--threads", 1,
                         "--held-request", held(package, free, folder / f"{arm}.held.json"),
                         "--output", fit)
    result["fit_seconds"] = round(time.monotonic() - started, 3)
    if code:
        return {**result, "failure": f"fit: {error[-300:]}"}
    fitted = read(fit)
    model = fitted.get("fit", fitted)
    result["iterations"] = len(model["iterations"])
    result["conditional_hessian_flags"] = len(
        (model.get("conditional_hessian_audit") or {}).get("flagged", []))
    ids = {p["id"]: p["value"] for p in model["model"]["parameters"]}
    result["estimates"] = {i: ids[i] for i in free}
    shape, true = shape_of(track, arm, {"scientific_model": model["model"]}), true_shape(track, truth)
    result["curve_error"] = {
        where: float(np.sqrt(np.mean((shape(x) - true(x)) ** 2) / np.mean(true(x) ** 2)))
        for where, x in zip(["inside", "beyond"], grid(track))}
    result["curve"] = shape(np.sort(np.concatenate(grid(track)))).tolist()
    if not model["converged"]:
        return {**result, "failure": f"the fit did not converge in {limit} iterations"}
    out = folder / f"{arm}.density.json"
    code, error = mantra("held-out-density", package, events["hidden"], "--request",
                         folder / "scoring.json", "--fit-result", fit, "--threads", 1,
                         "--output", out)
    if code:
        return {**result, "failure": f"density: {error[-300:]}"}
    density = read(out)
    if not density["qualified"] or density.get("log_predictive_density") is None:
        return {**result, "failure": "density: " + "; ".join(density.get("reasons", []))[:300]}
    result["log_density"] = {s["subject"]: s["log_predictive_density"] for s in density["subjects"]}
    result["coverage"] = coverage(folder, arm, package, fit, events)
    return result


def coverage(folder, arm, package, fit, events):
    out = folder / f"{arm}.simulated.json"
    code, error = mantra("simulate", package, events["hidden"], "--fit", fit, "--with-variability",
                         "--replicates", 400, "--seed", 447, "--threads", 1, "--output", out)
    if code:
        raise RuntimeError(error[-500:])
    drawn = {}
    for r in read(out)["records"]:
        drawn.setdefault(r["source_row"], []).append(r["simulated_observation"])
    out.unlink()
    # A cohort's rows are numbered once, so a row is a record.
    observed = {r["source_row"]: r["value"]
                for r in read(events["hidden"])["records"] if r["kind"] == "observation"}
    inside = 0
    for row, values in drawn.items():
        low, high = np.quantile(values, [0.05, 0.95])
        inside += bool(low <= observed[row] <= high)
    return inside / len(drawn)


def subset(document, subjects):
    keep = set(subjects)
    return {**document, "records": [r for r in document["records"] if r["subject"] in keep]}


def search(track, truth):
    """The two searches of cohort 0, each ending in its one hidden read."""
    folder = prepare(track, truth)
    digest = read(folder / "request.json")["parent_digest"]
    motifs = [T.proposal(f"motif-{k}", f"motif {k} of the fixed list", track, network, digest)
              for k, network in enumerate(T.enumerated(track))]
    found = {}
    for arm, proposals in [("enumerated", motifs), ("agent", agent_script(track, truth))]:
        if proposals is None:
            continue
        report = replay(folder, arm, proposals)
        chosen = report["choice"]["attempt"]
        found[arm] = {
            "attempts": [{k: a[k] for k in ("proposal", "status", "nonzero_slots", "gain")}
                         for a in report["attempts"]],
            "selected": report["choice"]["selected"], "reason": report["choice"]["reason"],
            "visible_trace_digest": report["visible_trace_digest"],
            "hidden_gain": report["hidden"]["gain"],
            "network": None if chosen is None else proposals[chosen]["edit"]["network"],
        }
    return found


def agent_script(track, truth):
    path = AGENTS / f"{track}-{truth}.json"
    return read(path)["proposals"] if path.exists() else None


def fresh(job):
    """One fresh cohort: every arm fitted and scored, or with `only` the parent and `networks`."""
    track, truth, seed, networks, *only = job
    folder = WORK / f"{track}-{truth}" / f"{'ablation' if only else 'cohort'}-{seed}"
    parts = T.split(PROTOCOL["data"]["train"], PROTOCOL["data"]["hidden"])
    document = T.cohort(track, truth, parts, seed)
    events = {}
    for part in ("train", "hidden"):
        events[part] = folder / f"{part}.events.json"
        T.write(subset(document, parts[part]), events[part])
    T.write(scoring(), folder / "scoring.json")
    base, free = folder.parent, T.TRACKS[track]["fit"]
    arms = {"parent": (base / "parent.json", free, "rtr")}
    if not only:
        simple, extra = T.simple_equation(track)
        T.write(simple, folder / "simple.package.json")
        arms["simple"] = (folder / "simple.package.json", free + extra, "rtr")
        trained, weights = T.trained_network(track, seed)
        T.write(trained, folder / "trained.package.json")
        arms["trained"] = (folder / "trained.package.json", free + weights,
                           PROTOCOL["fit"]["trained_network_optimizer"])
    for arm, network in networks.items():
        arms[arm] = (base / f"{arm}.package.json" if network else base / "parent.json", free, "rtr")
    rows = {}
    for arm, (package, free_here, optimizer) in arms.items():
        kept = arm in networks and networks[arm] is None
        rows[arm] = ({**rows["parent"], "arm": arm, "kept_baseline": True} if kept else
                     fit_and_score(folder, track, truth, arm, package, free_here, optimizer, events))
    base_density = rows["parent"].get("log_density")
    for row in rows.values():
        density = row.pop("log_density", None)
        row["gain"] = (None if density is None or base_density is None else
                       float(np.mean([density[s] - base_density[s] for s in base_density])))
    return {"track": track, "truth": truth, "cohort": seed, "arms": list(rows.values())}


def summarize(rows, arms):
    """Each arm over the fresh cohorts: the cohort is the unit, and a missing gain is counted."""
    table = []
    for arm in arms:
        mine = [next(a for a in row["arms"] if a["arm"] == arm) for row in rows]
        gains = [a["gain"] for a in mine if a["gain"] is not None]
        mean = float(np.mean(gains)) if gains else None
        half = (float(stats.t.ppf(0.975, len(gains) - 1) * np.std(gains, ddof=1)
                      / math.sqrt(len(gains))) if len(gains) > 1 else None)
        have = lambda key: [a[key] for a in mine if a.get(key) is not None]
        table.append({
            "arm": arm, "cohorts": len(mine), "without_a_gain": len(mine) - len(gains),
            "failures": sorted({a["failure"] for a in mine if a["failure"]}),
            "gain": mean, "lower": None if half is None else mean - half,
            "upper": None if half is None else mean + half,
            "coverage": float(np.mean(have("coverage"))) if have("coverage") else None,
            "curve_error": {w: float(np.median([e[w] for e in have("curve_error")]))
                            for w in ("inside", "beyond")} if have("curve_error") else None,
            "median_fit_seconds": float(np.median(have("fit_seconds"))),
        })
        curves = [a.pop("curve") for a in mine if "curve" in a]
        if curves:
            low, middle, high = np.quantile(curves, [0.05, 0.5, 0.95], axis=0)
            table[-1]["curve"] = {k: np.round(v, 5).tolist() for k, v in
                                  [("low", low), ("median", middle), ("high", high)]}
    return table


def without(network, layer, unit):
    """`network` with one unit silenced: its output reaches nothing, or is zero in the last layer."""
    cut = json.loads(json.dumps(network))
    if layer + 1 < len(cut["layers"]):
        after = cut["layers"][layer + 1]
        fan_in = cut["layers"][layer]["width"]
        for row in range(after["width"]):
            after["weights"][row * fan_in + unit] = {"constant": 0.0}
        return cut
    mine = cut["layers"][layer]
    fan_in = len(mine["weights"]) // mine["width"]
    for k in range(fan_in):
        mine["weights"][unit * fan_in + k] = {"constant": 0.0}
    if mine.get("bias"):
        mine["bias"][unit] = {"constant": 0.0}
    return cut


def ablate(track, truth, network, pool):
    """What each unit is worth: the background refitted without it, on the first three cohorts."""
    folder, cuts = prepare(track, truth), {"whole": network}
    for l, layer in enumerate(network["layers"]):
        for u in range(layer["width"]):
            cuts[f"without_{l + 1}_{u}"] = without(network, l, u)
    for arm, cut in cuts.items():
        apply(folder, arm, track, cut)
    rows = list(pool.map(fresh, [(track, truth, seed, cuts, True) for seed in (1, 2, 3)]))
    table = summarize(rows, list(cuts))
    for row in table:
        row.pop("curve", None)
    return table


def rebuild_error(track, network):
    """How far the function rebuilt from the agent's short description is from the network it
    describes: the relative root mean square over a grid of the design's whole range."""
    path = AGENTS / "rebuilt" / f"{track}.py"
    if network is None or not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"rebuilt_{track}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    amounts, renal = np.linspace(0, 300, 25), np.linspace(15, 130, 25)
    points = {"A": [[c] for c in np.linspace(0.5, 60, 60)], "C": [[w] for w in np.linspace(35, 130, 60)],
              "B": [[a, b] for a in amounts for b in amounts],
              "H": [[a, r] for a in amounts for r in renal]}[track]
    chosen, rebuilt = np.array(T.evaluate(network, points)), np.array([module.f(*p) for p in points])
    return float(np.sqrt(np.mean((rebuilt - chosen) ** 2) / np.mean(chosen**2)))


def fully_specified(track, truth, network):
    """The control: the parent's population values are the generating ones, nothing is estimated."""
    folder = prepare(track, truth)
    if network is None:
        return None
    truths = {"A": {"CL": 5.0, "E1": 40.0, "E2": 40.0, "SD_C": 0.1, "SD_1": 3.0, "SD_2": 3.0},
              "B": {"V1": 20.0, "V2": 8.0, "PROP_A": 0.1, "PROP_B": 0.1},
              "H": {"VR": 15.0, "PROP": 0.1}, "C": {"CL": 5.0, "PROP": 0.1}}[track]
    sds = {"A": [0.25, 0.2]}.get(track, [0.2] * len(
        read(folder / "parent.json")["scientific_model"]["random_effects"][0]["effects"]))
    control = folder / "control"
    model = T.TRACKS[track]["parent"]()
    m = model["scientific_model"]
    for p in m["parameters"]:
        p["value"] = truths.get(p["id"], p["value"])
    n = len(sds)
    m["random_effects"][0]["covariance"] = [[sds[r] ** 2 if r == c else 0.0 for c in range(n)]
                                            for r in range(n)]
    T.write(model, control / "parent.json")
    request = read(folder / "request.json")
    request["parent_digest"] = package_hash(control / "parent.json")
    request["fit"] = {"parameters": [], "max_iterations": 1}
    request["selection"]["minimum_gain"] = 0.0
    T.write(request, control / "request.json")
    T.write(read(folder / "events.json"), control / "events.json")
    report = replay(control, "agent", [T.proposal("chosen", "the agent's choice", track, network,
                                                  request["parent_digest"])])
    attempt = report["attempts"][0]
    return {"status": attempt["status"], "visible_gain": attempt["gain"],
            "hidden_gain": report["hidden"]["gain"]}


def run(mode, workers):
    data = PROTOCOL["data"]
    seeds = range(1, 1 + (1 if mode == "smoke" else data["fresh_cohorts"]))
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        searches = dict(zip(T.CELLS, pool.map(lambda cell: search(*cell), T.CELLS)))
        jobs = []
        for cell in T.CELLS:
            folder, found = prepare(*cell), searches[cell]
            networks = {"hand_written": T.hand_written(cell[0]),
                        **{arm: f["network"] for arm, f in found.items()}}
            for arm, network in networks.items():
                if network:
                    apply(folder, arm, cell[0], network)
            jobs += [(*cell, seed, networks) for seed in seeds]
        rows = list(pool.map(fresh, jobs))
        chosen = {cell: (found.get("agent") or {}).get("network") for cell, found in searches.items()}
        ablations = {cell: ablate(*cell, network, pool) for cell, network in chosen.items()
                     if network and mode == "full"}
    cells = []
    for cell in T.CELLS:
        mine = [r for r in rows if (r["track"], r["truth"]) == cell]
        arms = [a["arm"] for a in mine[0]["arms"]]
        cells.append({
            "track": cell[0], "truth": cell[1], "title": T.TRACKS[cell[0]]["title"],
            "search": searches[cell], "summary": summarize(mine, arms), "cohorts": mine,
            "ablation": ablations.get(cell),
            "rebuild_error": rebuild_error(cell[0], chosen[cell]) if cell[1] == "known" else None,
            "fully_specified": fully_specified(*cell, chosen[cell]),
            "true_curve": np.round(true_shape(*cell)(np.sort(np.concatenate(grid(cell[0])))),
                                   5).tolist(),
            "grid": np.sort(np.concatenate(grid(cell[0]))).tolist(),
        })
    return {
        "schema_version": "mantra.validation.iwsp-study/v1", "issue": 447, "mode": mode,
        "protocol": PROTOCOL, "cells": cells,
        "cost": {"wall_seconds": round(time.monotonic() - started, 1), "workers": workers,
                 "peak_child_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                                         / (2**20 if platform.system() == "Darwin" else 2**10), 1)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["folder", "propose", "run"])
    parser.add_argument("cell", nargs="?", help="a cell's code, for folder and propose")
    parser.add_argument("file", nargs="?")
    parser.add_argument("--mode", choices=["smoke", "full"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "run":
        if args.mode is None:
            parser.error("run needs --mode")
        report = run(args.mode, args.workers)
        T.write(report, Path(report_path(STUDY / "reports", "tracks", args.mode)))
        return
    if args.cell not in CELL_CODES:
        parser.error(f"no cell {args.cell}")
    if args.action == "folder":
        folder_for(args.cell, args.file)
        return
    try:
        answer = propose(*CELL_CODES[args.cell], args.file)
    except (KeyError, TypeError, ValueError) as error:
        # Nothing was spent: the file is not a proposal yet.
        answer = {"status": "not_a_proposal", "missing_or_malformed": str(error)[:120]}
    print(json.dumps(answer, indent=1))


if __name__ == "__main__":
    main()
