#!/usr/bin/env python3
"""Fresh-draw verification of an optimized decision (issue #66, acceptance: "regret/target-attainment
verification by fresh simulation draws").

An optimizer that picks a dose against one set of keyed variability draws can be optimistic about
that set. `python3 validation/scripts/decision_fresh_draws_evidence.py .` optimizes a shared dose over
the 12-child decision_oral scenario with log-normal IIV on CL and V (seed A), then re-evaluates the
selected dose and re-optimizes on independent *fresh* draw seeds, all through the real
`mantra design` CLI, and checks every number against references written here with no MANTRA code:

* the population optimum `ln D* = ln T - E[ln A]` and the exact expected loss, by product
  Gauss-Hermite quadrature over the two random effects;
* the target-attainment probability of the selected dose, by a large independent Monte Carlo;
* the out-of-sample regret, which for the squared log-ratio loss is exactly `(ln D_A - ln D_s)^2`.

Regenerates validation/decision_fresh_draws/README.md. Exits non-zero on any disagreement.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]
TARGET = 40.0
OMEGA = 0.3  # sqrt(0.09): the model's IIV standard deviation on both CL and V
BAND = (0.8, 1.25)  # target attainment: AUC within [0.8, 1.25] x target
DRAWS = 250  # variability draws per child
SEED_A = 20260929
FRESH = [11, 22, 33, 44, 55, 66, 77, 88]
SRC = "validation/decision/fixtures"
MODEL = f"{SRC}/decision_oral.model.json"
EVENTS = f"{SRC}/decision_oral.events.json"


def unit_auc(wt, eta_cl, eta_v):
    """AUC(0-24 h) of a unit dose at 0 and at 12 h, with the subject's individual CL and V."""
    cl = 4.0 * (wt / 70.0) ** 0.75 * np.exp(eta_cl)
    v = 20.0 * wt / 70.0 * np.exp(eta_v)
    ka = 1.2
    k = cl / v

    def cum(t):
        return ka / (v * (ka - k)) * ((1 - np.exp(-k * t)) / k - (1 - np.exp(-ka * t)) / ka)

    return cum(24.0) + cum(12.0)


def gauss_hermite(n=48):
    nodes, weights = np.polynomial.hermite_e.hermegauss(n)
    return nodes, weights / weights.sum()


NODES, WEIGHTS = gauss_hermite()


def log_auc_moments():
    """E[ln A] and Var[ln A] over the 12 children (equal weight) and both random effects, exactly."""
    total = total_sq = 0.0
    for wt in WTS:
        z_cl, z_v = np.meshgrid(NODES, NODES, indexing="ij")
        w = np.outer(WEIGHTS, WEIGHTS)
        log_a = np.log(unit_auc(wt, OMEGA * z_cl, OMEGA * z_v))
        total += float((w * log_a).sum())
        total_sq += float((w * log_a**2).sum())
    mean = total / len(WTS)
    return mean, total_sq / len(WTS) - mean**2


def expected_loss(dose, mean_log_a, var_log_a):
    """E[(ln(D A / T))^2] = Var[ln A] + (ln D + E[ln A] - ln T)^2 (the loss is quadratic in ln D)."""
    return var_log_a + (math.log(dose) + mean_log_a - math.log(TARGET)) ** 2


def attainment_probability(dose, draws=200_000, seed=7):
    """P(0.8 T <= D A <= 1.25 T) over children and random effects by an independent Monte Carlo."""
    rng = np.random.default_rng(seed)
    hits = 0.0
    for wt in WTS:
        auc = dose * unit_auc(wt, OMEGA * rng.standard_normal(draws), OMEGA * rng.standard_normal(draws))
        hits += float(np.mean((auc >= BAND[0] * TARGET) & (auc <= BAND[1] * TARGET)))
    return hits / len(WTS)


def metric(kind):
    return {"target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                           "event_side": "after"},
            "metric": {"kind": kind}}


def criteria():
    loss = {"id": "auc_loss", "role": "objective",
            "statistic": {"kind": "target_loss", "metric": metric("integral"), "error": "log_ratio",
                          "target": TARGET, "reduction": "mean_squared_error"}}
    attain = {"id": "attainment", "role": "report",
              "statistic": {"kind": "attainment", "conditions": [
                  {"metric": metric("integral"), "relation": ">=", "value": BAND[0] * TARGET},
                  {"metric": metric("integral"), "relation": "<=", "value": BAND[1] * TARGET}]}}
    return [loss, attain]


def request(seed):
    return {"schema_version": "mantra.decision-request/v1alpha1",
            "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                           "domain": {"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0},
                           "unit": "mg"}],
            "criteria": criteria(), "strategy": {"kind": "optimize"},
            "population": {"kind": "population", "draws": DRAWS, "seed": seed}}


def cli(root, *args):
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    subprocess.run([binary, "design", MODEL, EVENTS, *args], check=True, cwd=root)


def optimize(root, seed):
    fx = root / "validation/decision_fresh_draws/fixtures"
    name = f"optimize_seed_{seed}"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(request(seed), indent=2) + "\n").encode())
    out = root / f"validation/decision_fresh_draws/reports/{name}.json"
    cli(root, str(fx / f"{name}.decision-request.json"), "--output", str(out))
    report = json.loads(out.read_text())
    start = report["optimization"]["starts"][report["optimization"]["best_start"]]
    values = {c["id"]: c["value"] for c in report["candidates"][report["selection"]["selected"]]["criteria"]}
    return start["final_point"]["dose"][0], values, start["converged"], start["reason"]


def evaluate_at(root, seed, dose):
    fx = root / "validation/decision_fresh_draws/fixtures"
    name = f"evaluate_seed_{seed}"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(request(seed), indent=2) + "\n").encode())
    (fx / f"{name}.point.json").write_bytes((json.dumps({"dose": [dose]}) + "\n").encode())
    out = root / f"validation/decision_fresh_draws/reports/{name}.json"
    cli(root, str(fx / f"{name}.decision-request.json"), "--sensitivities", "--point",
        str(fx / f"{name}.point.json"), "--output", str(out))
    report = json.loads(out.read_text())
    return {c["id"]: c["value"] for c in report["criteria"]}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main(root):
    root = Path(root).resolve()
    style.use()
    failures = []
    mean_log_a, var_log_a = log_auc_moments()
    d_true = TARGET * math.exp(-mean_log_a)

    d_a, values_a, converged_a, reason_a = optimize(root, SEED_A)
    if not converged_a:
        failures.append(f"seed A did not converge: {reason_a}")

    rows, d_fresh, regrets, in_sample_gap = [], [], [], []
    fresh_loss, fresh_attain = [], []
    realisations = len(WTS) * DRAWS
    for seed in FRESH:
        at_a = evaluate_at(root, seed, d_a)
        d_s, values_s, converged_s, _ = optimize(root, seed)
        if not converged_s:
            failures.append(f"fresh seed {seed} did not converge")
        regret = at_a["auc_loss"] - values_s["auc_loss"]
        # The loss is quadratic in ln D, so the regret of using D_A on draws whose own optimum is
        # D_s is exactly (ln D_A - ln D_s)^2, whatever the draws are.
        exact = (math.log(d_a) - math.log(d_s)) ** 2
        if not (regret >= -1e-9 and abs(regret - exact) <= 1e-5 * max(exact, 1e-9) + 1e-9):
            failures.append(f"seed {seed}: regret {regret} vs (ln D_A - ln D_s)^2 = {exact}")
        d_fresh.append(d_s)
        regrets.append(regret)
        fresh_loss.append(at_a["auc_loss"])
        fresh_attain.append(at_a["attainment"])
        rows.append([seed, f"{d_s:.5g}", f"{at_a['auc_loss']:.5g}", f"{values_s['auc_loss']:.5g}",
                     f"{regret:.3e}", f"{exact:.3e}", f"{at_a['attainment']:.4f}"])

    ln_fresh = np.log(d_fresh)
    sd_ln = float(np.std(ln_fresh, ddof=1))
    n = len(FRESH)
    # 1. The optimum is the population optimum up to Monte Carlo error: seed A within 4 SD of one
    #    draw set, and the mean over fresh seeds within 4 SE of the mean.
    off_a = abs(math.log(d_a) - math.log(d_true))
    off_mean = abs(float(ln_fresh.mean()) - math.log(d_true))
    if off_a > 4 * sd_ln:
        failures.append(f"seed A optimum {d_a} is {off_a:.4f} in ln from the population optimum {d_true}, SD {sd_ln:.4f}")
    if off_mean > 4 * sd_ln / math.sqrt(n):
        failures.append(f"mean fresh optimum is {off_mean:.4f} in ln from the population optimum")
    # 2. Out-of-sample loss at D_A equals the exact expected loss up to Monte Carlo error, and the
    #    in-sample (seed A) cost is not optimistic beyond that error.
    exact_loss = expected_loss(d_a, mean_log_a, var_log_a)
    sd_loss = float(np.std(fresh_loss, ddof=1))
    if abs(float(np.mean(fresh_loss)) - exact_loss) > 4 * sd_loss / math.sqrt(n):
        failures.append(f"fresh mean loss {np.mean(fresh_loss)} vs exact expected loss {exact_loss}")
    optimism = float(np.mean(fresh_loss)) - values_a["auc_loss"]
    if abs(optimism) > 4 * sd_loss:
        failures.append(f"in-sample cost {values_a['auc_loss']} vs fresh mean {np.mean(fresh_loss)}: beyond MC error")
    # 3. Target attainment of D_A on fresh draws against an independent Monte Carlo of the same band.
    p_ref = attainment_probability(d_a)
    se_seed = math.sqrt(p_ref * (1 - p_ref) / realisations)
    worst = max(abs(a - p_ref) for a in fresh_attain)
    if worst > 4.5 * se_seed:
        failures.append(f"attainment {fresh_attain} vs independent {p_ref:.4f} (SE per seed {se_seed:.4f})")
    if abs(values_a["attainment"] - p_ref) > 4.5 * se_seed:
        failures.append(f"seed A attainment {values_a['attainment']} vs independent {p_ref:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(d_fresh, bins=6, color=style.TEAL, alpha=0.85, label="optimum on a fresh seed")
    ax[0].axvline(d_true, color=style.ORANGE, lw=1.6, label=f"population optimum {d_true:.2f} mg")
    ax[0].axvline(d_a, color=style.PURPLE, lw=1.6, ls="--", label=f"seed-A optimum {d_a:.2f} mg")
    ax[0].set_xlabel("optimal shared dose (mg)")
    ax[0].set_ylabel("fresh seeds")
    ax[0].set_title("The optimum on independent draws")
    ax[0].grid(True)
    ax[0].legend(fontsize=8)
    ax[1].scatter(range(n), fresh_attain, color=style.TEAL, zorder=3, label="seed-A dose on fresh draws")
    ax[1].axhline(p_ref, color=style.ORANGE, lw=1.6, label=f"independent Monte Carlo {p_ref:.3f}")
    ax[1].axhline(values_a["attainment"], color=style.PURPLE, lw=1.2, ls="--",
                  label=f"seed A (in-sample) {values_a['attainment']:.3f}")
    ax[1].axhspan(p_ref - 4.5 * se_seed, p_ref + 4.5 * se_seed, color=style.ORANGE, alpha=0.15)
    ax[1].set_xlabel("fresh seed")
    ax[1].set_ylabel("fraction of realisations with AUC in the band")
    ax[1].set_title("Target attainment out of sample")
    ax[1].grid(True)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision_fresh_draws/assets/fresh-draws.png", dpi=140)
    plt.close(fig)

    readme = f"""# Fresh-draw verification of an optimized decision (issue #66)

Generated by `just decision-fresh-draws` (`validation/scripts/decision_fresh_draws_evidence.py`). Do
not edit by hand.

An optimizer that chooses a decision against one set of keyed variability draws can be optimistic
about that set: its reported cost and attainment are in-sample. This verifies the selected decision
on independent **fresh** draw seeds through the real `mantra design` CLI, against references written
in the script with no MANTRA code.

Scenario: the 12-child `decision_oral` scenario (two doses 12 h apart, log-normal IIV on CL and V,
omega = {OMEGA:g}), one shared dose, AUC(0-24 h) against a target of {TARGET:g}. Population layer:
`{DRAWS}` variability draws per child ({realisations} realisations), seed A = {SEED_A}, then
{n} fresh seeds. Criteria: the mean-square log-ratio loss (objective) and the attainment of AUC in
[{BAND[0]:g}, {BAND[1]:g}] x target (report).

## Population references

* Loss and optimum, exactly: `E[(ln(D A / T))^2] = Var[ln A] + (ln D + E[ln A] - ln T)^2`, so
  `D* = T exp(-E[ln A])` with `E[ln A] = {mean_log_a:.6f}`, `Var[ln A] = {var_log_a:.6f}` by 48 x 48
  product Gauss-Hermite quadrature over the two random effects: **D* = {d_true:.5g} mg**.
* Attainment of a dose: an independent Monte Carlo (numpy, 200,000 draws per child).

## Results

Seed A (in-sample): optimum **{d_a:.5g} mg** (converged: {converged_a}, `{reason_a}`), loss
{values_a["auc_loss"]:.5g}, attainment {values_a["attainment"]:.4f}.

| fresh seed | optimum on that seed (mg) | loss of D_A on it | loss of its own optimum | regret of D_A | (ln D_A - ln D_s)^2 | attainment of D_A |
|---|---|---|---|---|---|---|
{chr(10).join("| " + " | ".join(str(c) for c in row) + " |" for row in rows)}

| check | value | reference | tolerance |
|---|---|---|---|
| seed-A optimum vs population optimum | ln-distance {off_a:.4f} | 0 | 4 x SD of one draw set ({sd_ln:.4f}) |
| mean of fresh optima vs population optimum | ln-distance {off_mean:.4f} | 0 | 4 x SD/sqrt({n}) |
| out-of-sample loss of D_A (mean of {n}) | {np.mean(fresh_loss):.5g} | exact {exact_loss:.5g} | 4 SE ({sd_loss / math.sqrt(n):.2e}) |
| in-sample loss (seed A) minus fresh mean | {values_a["auc_loss"]:.5g} - {np.mean(fresh_loss):.5g} = {-optimism:+.2e} | 0 (positive: seed A's draws were the harder set) | within 4 SD of one seed ({sd_loss:.2e}) |
| attainment of D_A, worst fresh seed | {worst:.4f} from reference | independent MC {p_ref:.4f} | 4.5 x binomial SE ({se_seed:.4f}) |

The regret of the seed-A dose on each fresh seed equals `(ln D_A - ln D_s)^2` to 1e-5 relative in
every row: the loss is quadratic in `ln D`, so this is an exact identity that only holds if the
optimizer found each seed's own optimum *and* the value-only evaluator agrees with it. Regret is
never negative. The in-sample cost differs from the fresh-draw mean by less than the seed-to-seed
Monte Carlo spread (here seed A's own draws happened to be the harder set, so its cost is *higher*,
not optimistic; with a smooth loss and a one-dimensional decision the optimizer's curse is small); the
attainment, an indicator rate the optimizer does not differentiate, is reproduced on every fresh
seed within binomial error of the independent estimate.

![fresh draws](assets/fresh-draws.png)
"""
    (root / "validation/decision_fresh_draws/README.md").write_bytes(readme.encode())
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print("fresh-draw verification agrees with every independent reference")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
