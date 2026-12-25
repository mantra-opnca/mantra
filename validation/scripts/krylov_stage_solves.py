#!/usr/bin/env python3
"""Issue #165: would a Krylov method solve a Rosenbrock stage more cheaply than the direct route?

Outside production: MANTRA solves every stage directly. For the stage matrix `I/(gamma h) - J` of a
semi-discretized field and of a densely coupled network, this counts the operations of unrestarted
GMRES (right preconditioned by nothing, the diagonal or the tridiagonal part) to a declared relative
residual, and of the elimination over the matrix's own nonzeros. Operation counts, not times: they do
not depend on the machine. A Krylov solve that does not reach its residual is a row with no count.

    python3 validation/scripts/krylov_stage_solves.py [ROOT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

GAMMA = 0.25  # Rodas4's diagonal coefficient.
SIZES = [16, 32, 64, 128, 256, 512]
STIFFNESS = [1.0, 1e2, 1e4]  # h times the Jacobian's largest entry in magnitude.
RESIDUALS = [1e-4, 1e-10]


def field(n):
    """Diffusion between zero-flux ends with saturable loss, at a smooth state: tridiagonal."""
    x = (np.arange(n) + 0.5) / n
    u = 1.0 + 0.5 * np.cos(np.pi * x)
    j = np.zeros((n, n))
    for i in range(n):
        for k in (i - 1, i + 1):
            if 0 <= k < n:
                j[i, k] += n * n
                j[i, i] -= n * n
        j[i, i] -= 0.5 / (0.5 + u[i]) ** 2
    return j


def network(n, rng):
    """A conservative network in which every state feeds every other, rates over four decades."""
    j = 10.0 ** rng.uniform(-4.0, 0.0, (n, n))
    np.fill_diagonal(j, 0.0)
    np.fill_diagonal(j, -j.sum(axis=0))
    return j


def elimination(matrix, right_sides):
    """Multiply-adds of LU without pivoting over the nonzeros and fill, then of the solves."""
    present = matrix != 0.0
    n, work = len(matrix), 0
    for p in range(n):
        rows = p + 1 + np.flatnonzero(present[p + 1:, p])
        columns = p + 1 + np.flatnonzero(present[p, p + 1:])
        work += len(rows) * (1 + len(columns))
        present[np.ix_(rows, columns)] = True
    return int(work + right_sides * present.sum())


def preconditioner(matrix, kind):
    if kind == "none":
        return (lambda v: v), 0
    n = len(matrix)
    if kind == "diagonal":
        diagonal = np.diag(matrix)
        return (lambda v: v / diagonal), n
    band = np.triu(np.tril(matrix, 1), -1)
    inverse = np.linalg.inv(band)
    return (lambda v: inverse @ v), 5 * n


def gmres(matrix, b, tolerance, kind):
    """Iterations to `tolerance`, the true residual then, and the multiply-adds; `None` past n."""
    apply, apply_cost = preconditioner(matrix, kind)
    n, nonzeros = len(b), int((matrix != 0.0).sum())
    beta = np.linalg.norm(b)
    basis, h = [b / beta], np.zeros((n + 1, n))
    work = 0
    for k in range(n):
        w = matrix @ apply(basis[k])
        for i in range(k + 1):
            h[i, k] = basis[i] @ w
            w = w - h[i, k] * basis[i]
        h[k + 1, k] = np.linalg.norm(w)
        work += nonzeros + apply_cost + 2 * n * (k + 1) + n
        target = np.zeros(k + 2)
        target[0] = beta
        y = np.linalg.lstsq(h[: k + 2, : k + 1], target, rcond=None)[0]
        x = apply(np.array(basis[: k + 1]).T @ y)
        residual = np.linalg.norm(b - matrix @ x) / beta
        if residual <= tolerance:
            return k + 1, float(residual), int(work + n * (k + 1))
        if h[k + 1, k] <= 1e-14 * beta:
            break
        basis.append(w / h[k + 1, k])
    return None, float(residual), None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    out = parser.parse_args().root / "validation/krylov_stage_solves/reports/krylov_stage_solves.json"
    rng = np.random.default_rng(165)
    rows = []
    for n in SIZES:
        for name, jacobian in (("field", field(n)), ("network", network(n, rng))):
            for stiffness in STIFFNESS:
                h = stiffness / np.abs(jacobian).max()
                matrix = np.eye(n) / (GAMMA * h) - jacobian
                b = rng.standard_normal(n)
                direct = elimination(matrix.copy(), 6)
                for residual in RESIDUALS:
                    for kind in ("none", "diagonal", "tridiagonal"):
                        iterations, reached, work = gmres(matrix, b, residual, kind)
                        rows.append({
                            "problem": name, "states": n, "h_times_largest": stiffness,
                            "relative_residual": residual, "preconditioner": kind,
                            "iterations": iterations, "reached": reached,
                            "krylov_operations_six_stages": None if work is None else 6 * work,
                            "direct_operations_six_stages": direct,
                            "krylov_over_direct": None if work is None else 6 * work / direct})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps({
        "schema_version": "mantra.krylov-stage-solves/v1alpha1", "issue": 165,
        "operation": "one multiply-add", "seed": 165, "rows": rows}, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
