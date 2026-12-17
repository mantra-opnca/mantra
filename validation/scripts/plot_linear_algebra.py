#!/usr/bin/env python3
"""Figure and README for the `linear_algebra` expression-node evidence (issue #68).

`python3 validation/scripts/plot_linear_algebra.py . --mode smoke|full` reads the tier's report
`examples/linear_algebra_evidence` wrote under validation/linear_algebra/reports/ and regenerates
the tier's figures and README, so the tables can never drift from the numbers: `--mode full` writes
assets/*.png and README.md, `--mode smoke` (run by `just validation`) writes assets/*-smoke.png and
README.smoke.md and never the full study's files (`evidence_tier.py`, issue #273).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()

OUT = Path(args.root).resolve() / "validation" / "linear_algebra"
(OUT / "assets").mkdir(parents=True, exist_ok=True)
report = json.loads((OUT / "reports" / f"evidence_{args.mode}.json").read_text())
if report["mode"] != args.mode:
    sys.exit(f"the {args.mode} evidence report says mode {report['mode']!r}")
style.use()


def figure_path(stem):
    return evidence_tier.asset_path(OUT / "assets", stem, "png", args.mode)


LABELS = {"solve": "solve over omega cells", "marginal": "marginal correction (control)"}
COLOURS = {"solve": style.TEAL, "marginal": style.ORANGE}
rows = {row["model"]: row for row in report["recovery"]}
truth = report["truth"]
bias_pct = 100.0 * (truth["marginal_bias_factor"] - 1.0)


def figure_recovery():
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for position, name in enumerate(("solve", "marginal")):
        row = rows[name]
        values = [100.0 * (e / row["truth"] - 1.0) for e in row["estimates"]]
        jitter = [position + 0.12 * ((i * 37) % 11 - 5) / 5 for i in range(len(values))]
        ax.scatter(jitter, values, s=24, color=COLOURS[name], alpha=0.8, zorder=3)
        ax.hlines(row["median_bias_pct"], position - 0.3, position + 0.3,
                  color=style.TEXT_LIGHT, lw=2, zorder=4)
    ax.axhline(0.0, color=style.TEXT_MUTED, ls="--", lw=1)
    ax.axhline(bias_pct, color=style.ORANGE, ls=":", lw=1)
    ax.text(1.45, bias_pct + 0.6, f"predicted marginal bias {bias_pct:+.1f}%",
            color=style.ORANGE, fontsize=7, ha="right")
    ax.set_xticks(range(2), [LABELS[n] for n in ("solve", "marginal")], fontsize=8)
    ax.set_ylabel("CLC estimate vs truth, %")
    ax.set_title("Mean clearance recovered through the default Rtr")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(figure_path("recovery"), dpi=150)
    plt.close(fig)


def five_table():
    five = report["five_by_five"]
    lines = ["| model | median CLC | median bias | seeds |", "|---|---|---|---|"]
    for row in five["recovery"]:
        values = sorted(row["estimates"])
        mid = values[len(values) // 2] if len(values) % 2 else 0.5 * (
            values[len(values) // 2 - 1] + values[len(values) // 2])
        lines.append(f"| {LABELS[row['model']]} | {mid:.4f} | {row['median_bias_pct']:+.1f}% | "
                     f"{len(values)} |")
    return "\n".join(lines)


def table():
    lines = ["| model | median CLC | median bias | seeds |", "|---|---|---|---|"]
    for name in ("solve", "marginal"):
        row = rows[name]
        values = sorted(row["estimates"])
        mid = values[len(values) // 2] if len(values) % 2 else 0.5 * (
            values[len(values) // 2 - 1] + values[len(values) // 2])
        lines.append(f"| {LABELS[name]} | {mid:.4f} | {row['median_bias_pct']:+.1f}% | "
                     f"{len(values)} |")
    return "\n".join(lines)


FIVE = ["BM1", "BM2", "BM3", "PROG", "SEV"]
FIVE_REPORT = report["five_by_five"]
FIVE_COVARIANCE = np.array(FIVE_REPORT["covariance"])
PATHS = {row["name"]: row for row in FIVE_REPORT["path_coefficients"]}


def numpy_slope(node):
    """The same solve in numpy, reading the covariance the node's omega cells name."""
    index = {name: i for i, name in enumerate(FIVE)}
    n = node["n"]
    matrix = np.array([[FIVE_COVARIANCE[index[c["row"]], index[c["col"]]]
                        for c in node["matrix"][r * n:(r + 1) * n]] for r in range(n)])
    vector = np.array([FIVE_COVARIANCE[index[c["row"]], index[c["col"]]] for c in node["vector"]])
    return float(np.linalg.solve(matrix, vector)[node["index"]])


def literalize(node):
    if isinstance(node, dict):
        if node.get("op") == "linear_algebra":
            return {"op": "constant", "value": numpy_slope(node)}
        return {key: literalize(value) for key, value in node.items()}
    if isinstance(node, list):
        return [literalize(value) for value in node]
    return node


def five_by_five():
    """The motivating case as a path model; see the README text.

    Reads each conditional slope MANTRA computes through its own solves (written by the evidence
    example) next to the path coefficient the covariance was built from, and checks the model
    against the same model with every solve replaced by a numpy literal.
    """
    fixtures = OUT / "fixtures"
    solve_model = json.loads((fixtures / "five_by_five_solve_initial.model.json").read_text())
    literal_model = literalize(solve_model)
    assert "linear_algebra" not in json.dumps(literal_model)
    (fixtures / "five_by_five_literal_initial.model.json").write_bytes(
        (json.dumps(literal_model, indent=2) + "\n").encode())
    objectives = {}
    for name, path in (("solve", fixtures / "five_by_five_solve_initial.model.json"),
                       ("literal", fixtures / "five_by_five_literal_initial.model.json")):
        out = subprocess.run(
            [str(OUT.parents[1] / "target" / "release" / "mantra"), "evaluate-population",
             str(path), str(fixtures / "five_by_five.events.json")],
            capture_output=True, text=True, check=True)
        objectives[name] = json.loads(out.stdout)["objective"]
    gap = abs(objectives["solve"] - objectives["literal"])
    assert gap < 1e-9 * abs(objectives["literal"]), objectives

    rows = []
    for name, row in PATHS.items():
        assert abs(row["mantra"] - row["construction"]) < 1e-10, (name, row)
        rows.append(f"| {name} | {row['construction']:+.6f} | {row['mantra']:+.6f} | "
                    f"{abs(row['mantra'] - row['construction']):.1e} |")
    # Direct + indirect = total, from MANTRA's own numbers.
    c = PATHS["SEV on PROG"]["mantra"]
    effects = []
    for j in range(1, 4):
        a = PATHS[f"PROG on BM{j}"]["mantra"]
        direct = PATHS[f"SEV on BM{j} (direct)"]["mantra"]
        total = PATHS[f"SEV on BM{j} (total)"]["mantra"]
        assert abs(direct + a * c - total) < 1e-10, (j, direct, a * c, total)
        effects.append((f"BM{j}", direct, a * c, total))
    effect_rows = [f"| {name} | {direct:+.5f} | {indirect:+.5f} | {direct + indirect:+.5f} | "
                   f"{total:+.5f} | {abs(direct + indirect - total):.1e} |"
                   for name, direct, indirect, total in effects]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.9))
    image = left.imshow(FIVE_COVARIANCE, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    left.set_xticks(range(5), FIVE, fontsize=7)
    left.set_yticks(range(5), FIVE, fontsize=7)
    left.set_title("baseline covariance (omega cells read)", fontsize=9)
    fig.colorbar(image, ax=left, shrink=0.8)
    positions = np.arange(3)
    directs = [e[1] for e in effects]
    indirects = [e[2] for e in effects]
    right.bar(positions - 0.27, directs, 0.25, color=style.TEAL, label="direct (4x4 solve)")
    right.bar(positions, indirects, 0.25, color=style.ORANGE, label="indirect via PROG (a x c)")
    right.bar(positions + 0.27, [e[3] for e in effects], 0.25, color=style.TEXT_LIGHT,
              label="total (separate 3x3 solve)")
    right.axhline(0.0, color=style.TEXT_MUTED, lw=1)
    right.set_xticks(positions, ["BM1", "BM2", "BM3"])
    right.set_title("effect of each biomarker on severity", fontsize=9)
    right.legend(fontsize=7)
    right.grid(axis="y")
    fig.tight_layout()
    fig.savefig(figure_path("five_by_five"), dpi=150)
    plt.close(fig)
    return "\n".join(rows), "\n".join(effect_rows), objectives, gap


README = """# `linear_algebra` expression node (issue #68)

`linear_algebra` is a scalar-output expression node over an `n x n` matrix of ordinary
expressions (entries may be `omega` cells, diagonal and off-diagonal): `solve` (component `index`
of `A x = b`), `det`, `inverse_entry` (`row`, `col`) and `quad_form` (`x' A x`), with `n` from 1 to
16. One generic Gauss-Jordan elimination over the dual-number carrier gives exact derivatives at
every order the backend carries; a numerically singular matrix is an explicit error. The motivating
case is a baseline variance-covariance matrix whose conditional slopes `Sigma_xx^-1 Sigma_xy` set
the independent effects of correlated baselines. Specification: `docs/model-ir.md`.

This page is the `{mode}` run. `just linear-algebra-full` (on demand) writes `README.md`;
`just linear-algebra` (part of `just validation`) writes `README.smoke.md` and smoke-marked figures
beside it, never the full study's.

## Recovery (primary evidence)

`eta_CL` and `eta_V` are correlated (`Omega = [[{o00}, {o01}], [{o01}, {o11}]]`), so the variance of
`eta_CL` given `eta_V` is `s2 = Omega_CC - Omega_CV beta` with `beta` the solution of
`Omega_VV beta = Omega_VC`, here `s2 = {s2:.4f}`. A modeler who wants `CLC` to be the mean clearance
at the typical volume writes `CL_i = CLC exp(eta_CL - s2/2)`, which needs a solve over covariance
cells. Cohorts are drawn by a generator independent of the engine ({n_seeds} seeds, 80 subjects
each) and fitted through the default `Rtr`. The control writes the marginal correction
`exp(-Omega_CC/2)`, which estimates `CLC exp(beta^2 Omega_VV/2)`, a factor `{factor:.4f}` too high.

![recovery](assets/{recovery_png})

{table}

## Motivating case: a 5x5 baseline covariance

Three biomarkers (BM1-BM3), a progression-rate baseline (PROG) and a severity-index baseline (SEV)
share one 5x5 covariance, and the model is a path model:

- each biomarker drives progression (`PROG = a . BM + eps_P`; a 3x3 solve over `omega` cells gives `a`);
- progression drives severity (`c`), and each biomarker also acts on severity *directly* (`d`), both
  from a 4x4 solve of severity on (BM1, BM2, BM3, PROG); the indirect effect of BM_j is `a_j c`;
- the independent impacts `eps_P = eta_PROG - a . eta_BM` and `eps_S = eta_SEV - d . eta_BM - c eta_PROG`
  are what the model adds on top of what the conditioned slopes predict, and both act on clearance.

The covariance is *built* from chosen path coefficients, so each slope MANTRA reads back through
its own solves has a ground truth that no solver produced:

| slope | built from | MANTRA (solve over omega cells) | abs. difference |
|---|---|---|---|
{path_rows}

![five by five](assets/{five_by_five_png})

Direct plus indirect equals the total effect, which is the slope of a *separate* 3x3 solve of severity
on the biomarkers alone (all values MANTRA's):

| biomarker | direct | indirect (a x c) | direct + indirect | total (3x3 solve) | abs. difference |
|---|---|---|---|---|---|
{effect_rows}

Evaluated through the real CLI on the seed-1 cohort, the model with every slope a solve has objective
`{objective_solve:.10f}` and the same model with every solve replaced by its numpy value gives
`{objective_literal:.10f}` (difference `{gap:.1e}`). The dense and matrix-free derivative routes also
agree on this model's first-iteration objective and gradient (the heavy test below). Cost is real: every
omega cell read is a derivative coordinate, so a model with seven solves over the block is much slower
per fit than one with literal slopes.

### Recovery for the 5x5 case

PK data inform only `CL` and `V`, so the 15 covariance cells of a 5x5 block are not identifiable from
them; asking for that recovery would be asking the data for something they cannot give. What they do
identify is the mean clearance, whose estimate depends on the block through the residual variances
`s2_P = Sigma_PP - Sigma_P,BM a` and `s2_S = Sigma_SS - Sigma_S,x (d, c)` of the two independent
impacts (Schur complements from the 3x3 and 4x4 solves). The block is held at its truth
(`--held-request`), one independent volume effect keeps a free covariance coordinate, and the data
are drawn by walking the path model forward (biomarkers, progression, severity), never through a
solve. The control writes the marginal correction `exp(-(Sigma_PP + Sigma_SS)/2)`, which absorbs
the explained variance `{explained:.3f}` and so estimates `CLC` times `exp({explained:.3f}/2) =
{five_factor:.4f}`.

{five_table}

This run fits {five_seeds} seed(s): the quick tier fits one (a single cohort of 80 carries about 4%
sampling noise in `CLC`); `just linear-algebra-full` and the heavy test use six. What does not depend on sampling is the
ratio of the two estimates, since both models fit the same data with the same held covariance:
marginal / solve = `{five_ratio:.4f}`, predicted `{five_factor:.4f}`.

Recovery of the covariance cells *through the derivative of the solve* is the 2x2 case above, where
the cells are free; the 5x5 derivative is checked by route agreement (below), not by recovery.

## Fixtures

Regenerated by the evidence example; any of them can be run through the real CLI.

| file | what it is |
|---|---|
| `fixtures/solve_initial.model.json` | the model whose `s2` is a `linear_algebra` solve over `omega` cells, at its start values (CLC and V off by 40% and 20%) |
| `fixtures/marginal_initial.model.json` | the control: the same model with the marginal correction `exp(-Omega_CC/2)` |
| `fixtures/population_seed1.events.json` | seed 1 of the generated cohort (80 subjects, truth CLC {clc}) |
| `fixtures/five_by_five_solve_initial.model.json`, `fixtures/five_by_five_marginal_initial.model.json` | the 5x5 path model with the conditional correction from its solves, and the marginal control |
| `fixtures/five_by_five_literal_initial.model.json` | the solve model with every `linear_algebra` node replaced by its numpy value (the objective check above) |
| `fixtures/five_by_five.events.json`, `fixtures/five_by_five.held-request.json` | seed 1 of the 5x5 cohort, and the sidecar holding the 5x5 covariance at its truth |
| `reports/five_by_five_fit_seed1.json` | `mantra fit --held-request` of the 5x5 solve fixture: converged, CLC = {five_fitted:.3f} (one seed) |
| `reports/solve_fit_seed1.json` | `mantra fit` of the solve fixture on the cohort: converged, CLC = {fitted:.3f} (one seed; the median over seeds is in the table above) |

`mantra fit validation/linear_algebra/fixtures/solve_initial.model.json validation/linear_algebra/fixtures/population_seed1.events.json`

## Derivative and value checks (every commit)

| claim | test |
|---|---|
| each function through order 2 (3x3 with a pivot swap, 5x5) against central differences; 2x2 closed forms; rejection of a malformed shape, a singular matrix and a `generic_ode` derivative | `cargo test -p mantra-model --lib linear_algebra` |
| orders 1-4 of the elimination through `HigherOrderDual` against differences of the next-lower order | `cargo test -p mantra-model --lib linalg::tests` |
| a 5x5 conditional-slope system over `omega` cells against an independent cofactor/Cramer evaluation, the normal equations `Sigma_xx beta = Sigma_xy`, and a 2x2 hand anchor | `cargo test -p mantra-reference --test linear_algebra` |
| a solve over off-diagonal and diagonal `omega` cells: objective equals the closed-form Schur complement literal, and the dense, matrix-free and simultaneous routes reach one optimum; the same read next to occasion effects is rejected by name | `cargo test -p mantra-cli --test omega_sigma_leaf_cli` |
| the 5x5 case above: objective equals the literal-slope model (independent cofactor/Cramer slopes); dense and matrix-free routes agree on objective and gradient | `cargo test -p mantra-cli --test omega_sigma_leaf_cli five_by_five` (agreement is every commit; the routes test is `just check-heavy`) |
| the 5x5 recovery above (6 seeds, solve within 10% of truth, marginal control near its predicted bias) | `cargo test --release -p mantra-fit --test linear_algebra_recovery -- --ignored` (`just check-heavy`) |
| the recovery above, with the assertion that the solve model is closer to truth than the control | `cargo test --release -p mantra-fit --test linear_algebra_recovery -- --ignored` (`just check-heavy`) |
| the PharmPy adapter rejects the node by name rather than dropping it | `adapters/pharmpy` pytest |

## Limits

- Inside `generic_ode` derivatives (issue #433) the node is one tape operation evaluated by the same
  elimination as the tree walk, to the bit on every carrier, with its pivot and singular decisions
  as guards of a recorded program; the lane carriers refuse it by name, and the affine proof reads it as a
  coefficient only where it reads no state. Checked by `cargo test -p mantra-model --lib linear_algebra`,
  `every_tape_operation_recorded_is_the_walk_to_the_bit`, and `cargo test -p mantra-engine --lib
  a_linear_algebra_right_hand_side_solves_to_the_michaelis_menten_oracle` (the Lambert-W oracle).
- A solve over `omega` cells differentiates on the plain single-level Laplace chain only; next to occasion, period or group tiers the `omega` rejection of issue #97 stands.
- The unit checker infers each matrix entry and leaves the result's unit free, with a note.
- Pivoting is a plain-value branch like `Select`; entries with zero value are never skipped, so
  derivatives are exact across a pivot swap.
"""

PATH_ROWS, EFFECT_ROWS, FIVE_OBJECTIVES, FIVE_GAP = five_by_five()
fit = json.loads((OUT / "reports" / "solve_fit_seed1.json").read_text())
FITTED = next(p["value"] for p in fit["model"]["parameters"] if p["id"] == "CLC")
assert fit["converged"]
five_fit = json.loads((OUT / "reports" / "five_by_five_fit_seed1.json").read_text())
FIVE_FITTED = next(p["value"] for p in five_fit["model"]["parameters"] if p["id"] == "CLC")
assert five_fit["converged"]
readme = evidence_tier.write_readme(OUT, args.mode, README.format(
    mode=args.mode,
    recovery_png=evidence_tier.asset_name("recovery", "png", args.mode),
    five_by_five_png=evidence_tier.asset_name("five_by_five", "png", args.mode),
    five_seeds=len(report["five_by_five"]["recovery"][0]["estimates"]),
    o00=truth["omega"][0][0], o01=truth["omega"][0][1], o11=truth["omega"][1][1],
    s2=truth["conditional_variance"], n_seeds=len(report["seeds"]),
    path_rows=PATH_ROWS, effect_rows=EFFECT_ROWS, objective_solve=FIVE_OBJECTIVES["solve"],
    objective_literal=FIVE_OBJECTIVES["literal"], gap=FIVE_GAP,
    five_fitted=FIVE_FITTED, explained=report["five_by_five"]["explained_variance"],
    five_factor=report["five_by_five"]["marginal_bias_factor"], five_table=five_table(),
    five_ratio=(lambda r: r["estimates"][0])(report["five_by_five"]["recovery"][1]) /
    report["five_by_five"]["recovery"][0]["estimates"][0],
    fitted=FITTED, clc=truth['CLC'], factor=truth["marginal_bias_factor"], table=table()),
    "linear-algebra-full")
figure_recovery()
print(f"wrote figures and {readme.name} ({args.mode}, {len(report['seeds'])} seeds)")
