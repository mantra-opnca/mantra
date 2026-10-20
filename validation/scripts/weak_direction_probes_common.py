"""Shared design of the weak-direction probe gates (issue #47).

The scenario family, the dataset template and the simulate-and-bind step are used by the approximation
gate (`weak_direction_probes_gate.py`) and by the uncertainty / convergence / model-discrimination outcomes
(`weak_direction_probes_outcomes.py`); keeping them here is what makes the second declaration score the same
12 scenarios as the first.
"""
import copy
import json
import math
import subprocess
from pathlib import Path

SCALES = [1.0, 3.0, 10.0]
IC50S = [10.0, 30.0, 100.0, 300.0]
SEED = 7
OBS_TIMES = [0.5, 1, 2, 4, 8, 12, 24]
N_SUBJECTS = 6


def paths(root):
    root = Path(root).resolve()
    return {"root": root, "bin": root / "target/release/mantra",
            "dir": root / "validation/weak_direction_probes",
            "curv": root / "validation/curvature_geometry"}


def mantra(root, *args, check=True, capture=False):
    p = paths(root)
    return subprocess.run([str(p["bin"]), *map(str, args)], check=check, cwd=p["root"],
                          stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                          stderr=subprocess.PIPE if capture else None, text=capture)


def base_model(root):
    return json.loads((paths(root)["curv"] / "fixtures/pkpd_irm.model.json").read_text())


def scenario_tag(s, ic50):
    return f"s{s:g}_ic{ic50:g}"


def scenarios():
    return [(s, ic50) for s in SCALES for ic50 in IC50S]


def template():
    recs, row = [], 0
    for s in range(1, N_SUBJECTS + 1):
        recs.append(dict(subject=f"s{s}", time=0.0, order=0, source_row=row, kind="dose",
                         administration="iv", amount=100.0 * (0.5 + 0.4 * s)))
        row += 1
        for t in OBS_TIMES:
            for ep in ("CONC", "RESP"):
                recs.append(dict(subject=f"s{s}", time=float(t), order=None, source_row=row,
                                 kind="observation", endpoint=ep, value=1.0))
                row += 1
    return dict(schema_version="mantra.events/v1alpha5",
                units={"time": "h", "amount": "mg", "concentration": "mg/L"}, records=recs)


def scenario_model(root, s, ic50):
    """The data-generating model of a scenario: IC50 set, both residual SDs scaled by `s`."""
    model = copy.deepcopy(base_model(root))
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == "IC50":
            p["value"] = ic50
        if p["id"].startswith("SIGMA_"):
            p["value"] *= s
    return model


def bind(events, observations):
    """Copy of `events` whose observation values come from `observations[(subject, time, endpoint)]`."""
    ev = copy.deepcopy(events)
    for r in ev["records"]:
        if r["kind"] == "observation":
            r["value"] = observations[(r["subject"], r["time"], r["endpoint"])]
    return ev


def anchor_events(root, tmp, tag, model):
    """The scenario's anchor dataset (seed `SEED`, one realisation); returns (model path, events path)."""
    tmp = Path(tmp)
    mpath = tmp / f"{tag}.model.json"
    mpath.write_bytes(json.dumps(model).encode())
    tpath = tmp / "template.json"
    tpath.write_bytes(json.dumps(template()).encode())
    sim = tmp / f"{tag}.sim.json"
    mantra(root, "simulate", mpath, tpath, "--seed", SEED, "--with-variability", "--output", sim)
    obs = {(r["subject"], r["time"], r["endpoint"]): r["simulated_observation"]
           for r in json.loads(sim.read_text())["records"]}
    epath = tmp / f"{tag}.events.json"
    epath.write_bytes(json.dumps(bind(template(), obs)).encode())
    return mpath, epath


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
