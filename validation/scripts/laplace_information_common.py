"""Issue #53 (`validation/laplace_information/`): what the study's scripts share.

The cells, seeds, sizes and every threshold are read from `protocol.json`, never restated here.
This module compares one information matrix with another and holds the frozen classification.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CLASSES = ["supported", "degraded", "unsupported"]


def load_protocol(directory):
    return json.loads((Path(directory) / "protocol.json").read_text())


def protocol_digest(protocol):
    """The digest a frozen protocol carries: of everything but the digest itself."""
    body = {k: v for k, v in protocol.items() if k != "frozen_digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def require_frozen(protocol):
    if protocol.get("status") != "frozen":
        raise SystemExit("the full tier runs only under a frozen protocol (protocol.json: status)")
    if protocol.get("frozen_digest") != protocol_digest(protocol):
        raise SystemExit("protocol.json was edited after it was frozen: its digest is not its own; "
                         "a change is an amendment with a new digest, never an edit")


def symmetric(matrix):
    """The matrix's symmetric part, or None where it holds a value that is not a number."""
    if matrix is None:
        return None
    a = np.array(matrix, dtype=float)
    return (a + a.T) / 2 if np.isfinite(a).all() else None


def inertia(a, cutoff):
    values = np.linalg.eigvalsh(a)
    limit = cutoff * np.abs(values).max()
    return {"positive": int((values > limit).sum()), "negative": int((values < -limit).sum()),
            "zero": int((np.abs(values) <= limit).sum())}


def relative(a, reference):
    """Eigenvalues of `a` relative to a positive definite `reference`, ascending, and the
    directions (columns, in the coordinates) that have them."""
    lower = np.linalg.cholesky(reference)
    half = np.linalg.solve(lower, a)
    white = np.linalg.solve(lower, half.T)
    values, vectors = np.linalg.eigh((white + white.T) / 2)
    return values, np.linalg.solve(lower.T, vectors)


def factor(values):
    """The largest factor between two positive definite informations in any direction."""
    return float(max(values[-1], 1.0 / values[0])) if values[0] > 0 else math.inf


def compare(laplace, reference, check, limits):
    """One Laplace information against one reference, whose own resolution is read from `check`.
    Two resolved matrices of different inertia disagree on what the records inform at all.

    The outcome is about the reference first: a side that cannot be believed is never evidence
    against the other."""
    h, r, c = symmetric(laplace), symmetric(reference), symmetric(check)
    cutoff = limits["null_relative"]
    if r is None or c is None:
        return {"outcome": "reference_incomplete"}
    found = {"reference_inertia": inertia(r, cutoff)}
    if found["reference_inertia"]["zero"]:
        return {"outcome": "reference_singular", **found}
    # The eigenvalues of r^-1 c: for an indefinite reference too, one where nothing moved.
    moved = np.linalg.eigvals(np.linalg.solve(r, c))
    found["reference_resolution"] = float(np.abs(moved - 1.0).max())
    if found["reference_resolution"] > limits["reference_resolution"]:
        return {"outcome": "reference_unresolved", **found}
    if h is None:
        return {"outcome": "laplace_incomplete", **found}
    found["laplace_inertia"] = inertia(h, cutoff)
    if found["reference_inertia"]["positive"] < len(r):
        same = found["laplace_inertia"] == found["reference_inertia"]
        return {"outcome": "reference_not_positive_definite" if same else "different_inertia", **found}
    values, directions = relative(h, r)
    found["relative_eigenvalues"] = [float(v) for v in values]
    if found["laplace_inertia"]["positive"] < len(h):
        return {"outcome": "different_inertia", **found}
    worst = directions[:, int(np.argmax(np.abs(np.log(values))))]
    weakest = [np.linalg.eigh(m)[1][:, 0] for m in (h, r)]
    cosine = min(1.0, abs(float(weakest[0] @ weakest[1])))
    return {
        "outcome": "compared", **found, "factor": factor(values),
        "most_different_direction": [float(v) for v in worst / np.linalg.norm(worst)],
        "weakest_direction_angle": math.degrees(math.acos(cosine)),
        "standard_error_ratios": [float(v) for v in np.sqrt(
            np.diag(np.linalg.inv(h)) / np.diag(np.linalg.inv(r)))],
    }


def classify(value, limits):
    """The frozen class of a largest factor (infinite where Laplace has no such information)."""
    if value <= limits["supported"]:
        return "supported"
    return "degraded" if value <= limits["degraded"] else "unsupported"


def upper_quantile(values, probability):
    """The smallest listed value with at least `probability` of them at or under it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(probability * len(ordered) - 1e-9) - 1)]


def write_json(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1, allow_nan=False) + "\n").encode())
