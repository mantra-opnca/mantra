#!/usr/bin/env python3
"""Figures and README for the decision-analysis validation (issue #66).

`python3 validation/scripts/plot_decision.py .` — reads the reports `mantra design` wrote, the
independent oracle comparison, draws the figures and regenerates validation/decision/README.md
(tables included) so the evidence cannot drift from the numbers.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

spec = importlib.util.spec_from_file_location("oracle", HERE / "decision_oracle.py")
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def fmt(x, digits=4):
    return f"{x:.{digits}g}"


def fig_shared(root, report):
    rows, info = oracle.shared_auc(report)
    fig, ax = plt.subplots(figsize=(7, 4))
    fine = [(k * 0.5, oracle.log_rmse(k * 0.5, oracle.WTS, 12.0)) for k in range(1, 400)]
    ax.plot([d for d, _ in fine], [l for _, l in fine], color=style.TEXT_MUTED, lw=1.2, label="continuous (relaxed) loss")
    ax.scatter([r["dose"] for r in rows], [r["engine"] for r in rows], color=style.TEAL, zorder=3, label="tablet candidates (MANTRA)")
    ax.axvline(info["continuous_optimum"], color=style.ORANGE, ls="--", lw=1, label=f"relaxed optimum {info['continuous_optimum']:.1f} mg (not a tablet)")
    ax.axvline(info["selected"], color=style.PINK, lw=1, label=f"selected {info['selected']:g} mg")
    ax.set_xscale("log")
    ax.set_xlabel("shared dose (mg)")
    ax.set_ylabel("RMSE of log(AUC / target)")
    ax.set_title("Discrete enumeration vs the relaxed optimum")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision/assets/shared_auc_target.png", dpi=140)
    plt.close(fig)
    return rows, info


def fig_multi(root, report):
    rows, info = oracle.multi_target(report)
    fig, ax = plt.subplots(figsize=(7, 4))
    doses = [r["dose"] for r in rows]
    ax.plot(doses, [r["auc_margin"] for r in rows], "o-", color=style.TEAL, label="AUC margin (min AUC - 8)")
    ax2 = ax.twinx()
    ax2.plot(doses, [r["trough_margin"] for r in rows], "s-", color=style.ORANGE, label="trough margin (1 - max trough)")
    ax.axhline(0, color=style.TEXT_MUTED, lw=0.8)
    ax.axvline(info["selected"], color=style.PINK, lw=1, label=f"selected {info['selected']:g} mg")
    ax.set_xscale("log")
    ax.set_xlabel("shared dose (mg)")
    ax.set_ylabel("AUC margin")
    ax2.set_ylabel("trough margin")
    ax.set_title("One candidate evaluation, two constraints")
    ax.grid(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(root / "validation/decision/assets/multi_target.png", dpi=140)
    plt.close(fig)
    return rows, info


def fig_attainment(root, report):
    doses, joint, auc_m, cmax_m = [], [], [], []
    for cand in report["candidates"]:
        doses.append(cand["assignment"]["dose"][0])
        joint.append(oracle.crit(cand, "joint_attainment")["value"])
        auc_m.append(oracle.crit(cand, "auc_marginal")["value"])
        cmax_m.append(oracle.crit(cand, "cmax_marginal")["value"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(doses, auc_m, "o-", color=style.TEAL, label="P(AUC >= 12)")
    ax.plot(doses, cmax_m, "s-", color=style.ORANGE, label="P(Cmax <= 3)")
    ax.plot(doses, joint, "D-", color=style.PINK, label="P(both) evaluated per draw")
    ax.plot(doses, [min(a, c) for a, c in zip(auc_m, cmax_m)], ":", color=style.TEXT_MUTED, label="min of the marginals")
    ax.set_xscale("log")
    ax.set_xlabel("shared dose (mg)")
    ax.set_ylabel("population attainment")
    ax.set_title("Joint attainment is not a marginal rate")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision/assets/attainment_joint.png", dpi=140)
    plt.close(fig)
    return doses, joint, auc_m, cmax_m


README = """# Decision analysis: choosing an intervention (issue #66)

`mantra design MODEL EVENTS REQUEST` chooses a dose amount, interval, lag or banded dosing
policy against declared exposure criteria. A **decision is applied to an event scenario**; it is
not a model parameter and not a random effect. The scientific model, the scenario template, the
decision request and the runtime policy stay separate artifacts: the model hash below never moves
with the request, and each candidate carries the fingerprint of its own materialised scenario.

Contracts: [`decision-request`](../../schemas/decision-request.schema.json) and
[`decision-report`](../../schemas/decision-report.schema.json) (`v1alpha1`). Everything here is
model-informed decision evidence conditional on the fitted point estimate, the declared scenario
and the declared population treatment — not a prescribing recommendation. Implemented: exact
enumeration over discrete choices, per-band separable selection, ordered-band dynamic programming.
Explicit rejections (with the reason in the error): continuous domains and `optimize`
(decision sensitivities, stages 3-4), `scan` (#65), parameter treatments other than
`conditional_point_estimate` (stage 5), infusion rate/duration decisions.

Fixture: a one-compartment oral model with allometric CL and V (`WT` covariate, 12 children,
6-70 kg) and two doses per subject. Every value below is recomputed by
`validation/scripts/decision_oracle.py` from the closed-form exposure of the typical subject,
which shares no code with MANTRA. {oracle_line}

## Discrete enumeration never reports the relaxed optimum

Target: AUC(0-12 h) = 12 mg h/L, loss = RMSE of `log(AUC/target)` over the 12 subjects, tablet
grid 5-160 mg. The relaxed continuous optimum ({cont_opt:.1f} mg, loss {cont_loss:.4f}) is not
a tablet; enumeration selects {sel:g} mg (loss {grid_loss:.4f}).

![shared dose](assets/shared_auc_target.png)

{shared_table}

## Multiple targets, one evaluation

Maximise mean Cmax subject to `min AUC >= 8` and `max trough <= 1` (hard constraints). Both are
computed from the *same* candidate scenario. The best feasible candidate is {msel:g} mg; the
tightest constraint at it is `{tight}`. The 120 and 160 mg candidates have a larger objective but
violate the trough bound and are not chosen. Bounds that cannot hold together return a structured
infeasibility (`infeasible.decision-request.json`: status `{inf_status}`, least-infeasible
candidates {inf_least}) rather than dropping a target.

![multi target](assets/multi_target.png)

{multi_table}

## Joint versus marginal population attainment

300 variability draws per subject (`{den}` realisations per candidate). Joint attainment
`P(AUC >= 12 and Cmax <= 3)` is evaluated per realisation before the fraction is taken; it lies
strictly below the smaller marginal rate wherever the two conditions fail on different draws, so
it cannot be inferred from the marginals (reported here with the `report` role).

![joint attainment](assets/attainment_joint.png)

{attainment_table}

## Group decisions, intervals, lineage and collisions

* `group_dose`: two decisions bind by dose tag (`GROUP = LIGHT`/`HEAVY`) and criteria are scoped to
  each group; the per-group losses match the closed form (see `crates/mantra-cli/tests/design_cli.rs`).
* `interval`: a `dose_interval` decision places the k-th dose at `t0 + k * interval`; the 12 h
  candidate reproduces the template scenario's fingerprint exactly.
* `collision`: a decision that puts two doses at one instant without explicit order fails each
  candidate with a structured message and selection status `no_evaluable_candidate` — nothing is
  silently reordered.

## Weight bands

`banded_separable`: four bands (cutpoints 10/30/55 kg), one tablet dose per band, selected per band
from an additive per-subject loss (the published fixed-band factorisation). `band_dp`: the
cutpoints are also fitted by exact dynamic programming over contiguous bands (minimum two children
per band) — an extension, not the published method. The DP is compared with a brute force over
every cutpoint subset and with the fixed bands.

{band_table}

{dp_line}

## Reproduce

`just decision` (a few seconds; needs the release binary, which `just validation` builds first).
"""


def main(root):
    root = Path(root)
    style.use()
    (root / "validation/decision/assets").mkdir(parents=True, exist_ok=True)
    rep = lambda name: json.loads((root / f"validation/decision/reports/{name}.json").read_text())
    req = lambda name: json.loads((root / f"validation/decision/fixtures/{name}.decision-request.json").read_text())

    shared_rows, sinfo = fig_shared(root, rep("shared_auc_target"))
    multi_rows, minfo = fig_multi(root, rep("multi_target"))
    att = rep("attainment_joint")
    doses, joint, am, cm = fig_attainment(root, att)
    infeasible = rep("infeasible")
    summary = json.loads((root / "validation/decision/reports/oracle_summary.json").read_text())
    ok = all(v["ok"] for v in summary.values())

    shared_table = md_table(["dose (mg)", "MANTRA", "oracle", "agree"],
                            [[f"{r['dose']:g}", fmt(r["engine"]), fmt(r["oracle"]), "yes" if r["ok"] else "**NO**"] for r in shared_rows])
    multi_table = md_table(["dose (mg)", "mean Cmax", "min AUC", "AUC margin", "max trough", "trough margin", "feasible", "agree"],
                           [[f"{r['dose']:g}", fmt(r["cmax_mean"]), fmt(r["auc_min"]), fmt(r["auc_margin"]), fmt(r["trough_max"]),
                             fmt(r["trough_margin"]), "yes" if r["feasible"] else "no", "yes" if r["ok"] else "**NO**"] for r in multi_rows])
    attainment_table = md_table(["dose (mg)", "P(AUC>=12)", "P(Cmax<=3)", "joint", "min of marginals"],
                                [[f"{d:g}", fmt(a), fmt(c), fmt(j), fmt(min(a, c))] for d, j, a, c in zip(doses, joint, am, cm)])
    sep_req, sep_rep = req("banded_separable"), rep("banded_separable")
    sep_rows = oracle.separable(sep_rep, sep_req)
    band_table = md_table(["band (kg)", "children", "selected dose (MANTRA)", "oracle", "agree"],
                          [[["<10", "10-30", "30-55", ">=55"][r["band"]], r["subjects"], f"{r['engine']:g}", f"{r['oracle']:g}", "yes" if r["ok"] else "**NO**"] for r in sep_rows])
    dp_req, dp_rep = req("band_dp"), rep("band_dp")
    dp = oracle.band_dp(dp_rep, dp_req)
    fixed_loss = oracle.crit(sep_rep["candidates"][0], "auc_target")["value"]
    dp_loss = oracle.crit(dp_rep["candidates"][0], "auc_target")["value"]
    dp_line = (f"Fitted cutpoints {dp['engine_cutpoints']} kg with doses {dp['engine_values']} mg give RMSE "
               f"{dp_loss:.4f} against {fixed_loss:.4f} for the fixed 10/30/55 kg bands; the brute force over "
               f"all cutpoint subsets finds cutpoints {dp['oracle_cutpoints']} and doses {dp['oracle_values']} "
               f"(additive cost {dp['oracle_total']:.6f} vs the DP's {dp['engine_total']:.6f}).")
    first = rep("shared_auc_target")
    body = README.format(
        oracle_line=f"**Oracle agreement: {'all cases agree' if ok else 'DISAGREEMENT'}.**",
        cont_opt=sinfo["continuous_optimum"], cont_loss=sinfo["continuous_loss"], sel=sinfo["selected"],
        grid_loss=sinfo["grid_loss"], shared_table=shared_table, msel=minfo["selected"], tight=minfo["tightest"],
        inf_status=infeasible["selection"]["status"], inf_least=infeasible["selection"]["least_infeasible"],
        multi_table=multi_table, den=att["candidates"][0]["criteria"][0]["denominators"]["requested"],
        attainment_table=attainment_table, band_table=band_table, dp_line=dp_line)
    body += f"\nModel hash of every report: `{first['model_hash']}`.\n"
    (root / "validation/decision/README.md").write_bytes(body.encode())
    print("wrote decision figures and README; oracle agreement:", ok)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
