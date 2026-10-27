#!/usr/bin/env python3
"""Fixtures and start ensembles of issue #305's poor-start ablation (`validation/first_order_recovery`).

Two disjoint sets, each simulated here from its declared truth with its own seed:

* `development/`: the pilot's fixtures, the only ones any run may read before the protocol is frozen;
* `held_out/`: the same designs at other seeds, written now so they are fixed before the freeze, and
  read only by the held-out phase of `first_order_recovery_run.py`, which refuses to run until
  `protocol.json` is frozen.

Designs (one-compartment oral, exponential IIV on CL, V and Ka unless stated):

* `oral_rich`: 40 subjects, 8 observations each, combined error;
* `oral_sparse`: 40 subjects, 2 or 3 observations each, combined error;
* `oral_high_iiv_proportional`: 40 subjects, 6 observations, CL variance 0.8 and V 0.5 with a 0.7
  correlation, strongly mean-dependent proportional error: where the first-order law is a poor
  approximation and may mislead;
* `oral_near_boundary_omega`: 40 subjects, 6 observations, CL/V correlation 0.97 and a Ka variance
  near zero;
* `lmm`: the linear mixed model of `validation/first_order_gaussian`, 30 subjects of 2 to 7
  observations, where the first-order law is exact.

Each fixture's starts (`<fixture>.starts.json`) are the ordinary start (the truth) and a crossed
2^4 design of adverse errors in chart units: the fixed effects (every positive-domain fixed effect
moved by +-ln 2.5, the sign alternating by parameter), the residual scales (+-ln 3), the Omega
scale (variances times 0.2 or 5) and the CL/V correlation (0 or 0.6 of the truth's sign reversed).
Perturbations along the reference Fisher's eigenvectors at declared information distances are made
by the runner from the truth's first-order Fisher information, since they need mantra's layout.
Everything is deterministic (`numpy.random.default_rng`).
"""
import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/first_order_recovery/fixtures"
SOURCE = ROOT / "validation/first_order_gaussian/fixtures"
TIMES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 24.0]
DOSE = 100.0


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def oral(cl, v, ka, t):
    k = cl / v
    return DOSE * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def corr_cov(variances, correlation):
    sd = np.sqrt(variances)
    c = np.diag(variances).astype(float)
    c[0, 1] = c[1, 0] = correlation * sd[0] * sd[1]
    return c


DESIGNS = {
    "oral_rich": dict(kind="oral", subjects=40, sizes=[8], error="combined",
                      omega=corr_cov([0.09, 0.04, 0.25], 0.5)),
    "oral_sparse": dict(kind="oral", subjects=40, sizes=[2, 3], error="combined",
                        omega=corr_cov([0.09, 0.04, 0.25], 0.5)),
    "oral_high_iiv_proportional": dict(kind="oral", subjects=40, sizes=[6], error="proportional",
                                       omega=corr_cov([0.8, 0.5, 0.25], 0.7)),
    "oral_near_boundary_omega": dict(kind="oral", subjects=40, sizes=[6], error="combined",
                                     omega=corr_cov([0.09, 0.04, 1e-4], 0.97)),
    "lmm": dict(kind="lmm", subjects=30, sizes=[2, 3, 4, 5, 6, 7]),
}
SEEDS = {"development": 30501, "held_out": 30599}


def oral_model(design):
    template = "oral_proportional" if design["error"] == "proportional" else "oral_combined"
    model = json.loads((SOURCE / f"{template}.model.json").read_text())
    model["scientific_model"]["random_effects"][0]["covariance"] = design["omega"].tolist()
    return model


def simulate_oral(model, design, rng):
    sm = model["scientific_model"]
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    records, row = [], 0
    for s in range(design["subjects"]):
        subject = f"subject-{s + 1}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": DOSE})
        row += 1
        eta = rng.multivariate_normal(np.zeros(3), design["omega"])
        cl, v, ka = (values[n] * np.exp(e) for n, e in zip(("CL", "V", "Ka"), eta))
        size = design["sizes"][s % len(design["sizes"])]
        for t in sorted(rng.choice(TIMES, size=size, replace=False).tolist()):
            f = oral(cl, v, ka, t)
            var = (values.get("SIGMA_ADD", 0.0) ** 2) + (values["SIGMA_PROP"] * f) ** 2
            y = f + np.sqrt(var) * rng.standard_normal()
            if y <= 0:
                y = 1e-3
            records.append({"subject": subject, "time": float(t), "order": None, "source_row": row,
                            "kind": "observation", "value": round(float(y), 6)})
            row += 1
    return records


def simulate_lmm(model, design, rng):
    sm = model["scientific_model"]
    a, b = (p["value"] for p in sm["parameters"][:2])
    sigma = sm["parameters"][2]["value"]
    omega = np.array(sm["random_effects"][0]["covariance"])
    records, row = [], 0
    for s in range(design["subjects"]):
        eta = rng.multivariate_normal(np.zeros(2), omega)
        size = design["sizes"][s % len(design["sizes"])]
        for t in sorted(rng.choice([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0], size=size, replace=False).tolist()):
            y = (a + eta[0]) + (b + eta[1]) * t + sigma * rng.standard_normal()
            records.append({"subject": f"subject-{s + 1}", "time": float(t), "order": None, "source_row": row,
                            "kind": "observation", "value": round(float(y), 6)})
            row += 1
    return records


def starts(model):
    """The ordinary start and the crossed 2^4 adverse design, as parameter overrides."""
    sm = model["scientific_model"]
    truth = {p["id"]: p["value"] for p in sm["parameters"]}
    omega = np.array(sm["random_effects"][0]["covariance"])
    fixed = [p for p in sm["parameters"] if p["role"] != "residual"]
    residual = [p for p in sm["parameters"] if p["role"] == "residual"]
    out = [{"id": "ordinary", "kind": "ordinary", "parameters": truth, "covariance": omega.tolist()}]
    for f in (-1, 1):
        for r in (-1, 1):
            for o in (-1, 1):
                for c in (0, 1):
                    values = dict(truth)
                    for k, p in enumerate(fixed):
                        sign = f if k % 2 == 0 else -f
                        if p["domain"] == "real":
                            values[p["id"]] = p["value"] + sign * 2.0 * max(1.0, abs(p["value"])) * 0.5
                        else:
                            values[p["id"]] = p["value"] * 2.5 ** sign
                    for p in residual:
                        values[p["id"]] = p["value"] * 3.0 ** r
                    sd = np.sqrt(np.diag(omega)) * np.sqrt(5.0 ** o)
                    corr = np.diag(1 / np.sqrt(np.diag(omega))) @ omega @ np.diag(1 / np.sqrt(np.diag(omega)))
                    if c and omega.shape[0] > 1:
                        corr = corr.copy()
                        target = -0.6 * np.sign(corr[0, 1]) if corr[0, 1] != 0 else 0.6
                        corr[0, 1] = corr[1, 0] = target
                    cov = np.diag(sd) @ corr @ np.diag(sd)
                    out.append({
                        "id": f"adverse_f{'+' if f > 0 else '-'}_r{'+' if r > 0 else '-'}_o{'+' if o > 0 else '-'}_c{c}",
                        "kind": "adverse", "parameters": values, "covariance": cov.tolist(),
                    })
    return out


def main():
    for split, seed in SEEDS.items():
        rng = np.random.default_rng(seed)
        for name, design in DESIGNS.items():
            if design["kind"] == "lmm":
                model = json.loads((SOURCE / "lmm.model.json").read_text())
                records = simulate_lmm(model, design, rng)
                events = json.loads((SOURCE / "lmm.events.json").read_text())
            else:
                model = oral_model(design)
                records = simulate_oral(model, design, rng)
                events = json.loads((SOURCE / "oral.events.json").read_text())
            model = copy.deepcopy(model)
            model["scientific_model"]["id"] = f"first-order-recovery-{name}"
            events["records"] = records
            write(DIR / split / f"{name}.model.json", model)
            write(DIR / split / f"{name}.events.json", events)
            write(DIR / split / f"{name}.starts.json", {"fixture": name, "starts": starts(model)})


if __name__ == "__main__":
    main()
