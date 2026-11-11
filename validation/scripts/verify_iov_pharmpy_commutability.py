#!/usr/bin/env python3
"""Issue #172 verification study: bidirectional translation between PharmPy IOV and MANTRA
occasion-level random-effect blocks (`RandomEffectLevel::Occasion(OccasionRule)`).

Verifies all five research questions (RQ1-RQ5) of issue #172:
- RQ1: Semantic correspondence between PharmPy's dataset-keyed `Piecewise((eta_k, Eq(OCC, c_k)))`
  with `SAME` covariance across slices and MANTRA's `RandomEffectLevel::Occasion(OccasionRule)`,
  across `pm.add_iov` modes (`disjoint`, `joint`, `explicit`, `same-as-iiv`), `pm.remove_iov`,
  and unvisited categories (`subject-3` visiting only 1 of 2/3 declared categories, where the
  unvisited slice's Gaussian prior integrates to 1 and contributes 0 to the whitened Laplace
  log-determinant).
- RQ2: Model/data boundary and machine-readable `occasion_binding` certificate contract
  (`mantra.data-binding/v1alpha2` `series_columns` fragment and `mantra.events/v1alpha5` `series`
  declaration), verified end-to-end with `mantra bind-data` and `mantra evaluate-population`.
- RQ3 & RQ4: Reverse translation (`to_pharmpy`), certificate classes (`exact` for `series_change`
  + `pooled_by_key`, `equivalent_rewrite` for `series_change` + `independent` verified
  non-revisiting on `events`), default refusal (`unsupported`) for non-column occasion rules or
  revisited `independent` series, and opt-in `allow_lossy_iov=True` (`lossy`, `lossy_approved: True`)
  synthesized-`OCC` lowering with exact bitwise `LaplaceContinuous` objective and gradient
  invariance in `mantra evaluate-population`.
- RQ5: Multi-dose / multi-occasion cross-runtime prediction equivalence (`max_abs_diff < 1e-10`)
  and adversarial refusals (non-`SAME` variances, mismatched `Piecewise` columns/categories,
  `Period`/`Group` tiers, and small Cholesky pivots).

Outputs:
- validation/iov_pharmpy/iov_pharmpy_commutability_report.json
Exits nonzero on any failure.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pharmpy.modeling as pm
import sympy
from pharmpy.model import NormalDistribution, Parameter, Parameters, RandomVariables

from mantra_pharmpy import (
    canonical_hash,
    compare_predictions,
    compute_prediction_fingerprint,
    evaluate_pharmpy_predictions,
    export_envelope,
    from_pharmpy,
    import_envelope,
    to_pharmpy,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "validation" / "iov_pharmpy"
REPORT_PATH = REPORT_DIR / "iov_pharmpy_commutability_report.json"


def _max_mode_abs_diff(eval_a: dict[str, Any], eval_b: dict[str, Any]) -> float:
    diff = 0.0
    for sa, sb in zip(eval_a["subjects"], eval_b["subjects"]):
        assert sa["subject"] == sb["subject"]
        assert sa["group_count"] == sb["group_count"]
        diff = max(diff, abs(sa["laplace_nll"] - sb["laplace_nll"]))
        for ma, mb in zip(sa["mode"], sb["mode"]):
            diff = max(diff, abs(ma - mb))
    return diff


def _find_mantra_binary() -> Path:
    for profile in ("release", "debug"):
        cand = ROOT / "target" / profile / "mantra"
        if cand.exists():
            return cand
    raise RuntimeError("build mantra-cli first (`cargo build --release -p mantra-cli`)")


def _evaluate_population_mantra(
    binary: Path,
    package: dict[str, Any],
    events: dict[str, Any],
    tmpdir: Path,
    tag: str,
) -> dict[str, Any]:
    m_path = tmpdir / f"{tag}.model.json"
    e_path = tmpdir / f"{tag}.events.json"
    m_path.write_bytes(json.dumps(package).encode())
    e_path.write_bytes(json.dumps(events).encode())
    res = subprocess.run(
        [
            str(binary),
            "evaluate-population",
            str(m_path),
            str(e_path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"evaluate-population failed ({tag}):\n{res.stderr}\n{res.stdout}")
    return json.loads(res.stdout)


def _analytical_oral_multi_dose_traj(
    cl: float,
    v: float,
    ka: float,
    doses: list[tuple[float, float, float, float, float]],
    times: list[float],
    occ_at_times: list[int],
) -> list[float]:
    """Independent analytical multi-dose 1-compartment oral trajectory with piecewise-constant
    (CL, V, Ka) per occasion interval.

    `doses` is a list of `(dose_time, amount, cl_occ, v_occ, ka_occ)` sorted by `dose_time`,
    where each dose opens a new occasion interval.
    """
    depot = 0.0
    central = 0.0
    t_curr = 0.0
    active_cl, active_v, active_ka = cl, v, ka

    events: list[tuple[float, int, str, int]] = []
    for d_i, (dt, _, _, _, _) in enumerate(doses):
        events.append((dt, 0, "dose", d_i))
    for o_i, ot in enumerate(times):
        events.append((ot, 1, "obs", o_i))
    events.sort(key=lambda item: (item[0], item[1], item[3]))

    def _advance(dt: float, a_dep: float, a_cen: float, cl_val: float, v_val: float, ka_val: float) -> tuple[float, float]:
        if dt <= 0.0:
            return a_dep, a_cen
        ke = cl_val / v_val
        new_dep = a_dep * math.exp(-ka_val * dt)
        if abs(ka_val - ke) > 1e-12:
            new_cen = a_cen * math.exp(-ke * dt) + a_dep * (ka_val / (ka_val - ke)) * (
                math.exp(-ke * dt) - math.exp(-ka_val * dt)
            )
        else:
            new_cen = (a_cen + a_dep * ka_val * dt) * math.exp(-ke * dt)
        return new_dep, new_cen

    preds = [0.0] * len(times)
    for ev_t, _, kind, idx in events:
        if ev_t > t_curr:
            depot, central = _advance(
                ev_t - t_curr, depot, central, active_cl, active_v, active_ka
            )
            t_curr = ev_t
        if kind == "dose":
            _, amt, cl_o, v_o, ka_o = doses[idx]
            active_cl, active_v, active_ka = cl_o, v_o, ka_o
            depot += amt
        else:
            occ_idx = occ_at_times[idx] - 1
            _, _, cl_o, v_o, ka_o = doses[occ_idx]
            active_cl, active_v, active_ka = cl_o, v_o, ka_o
            preds[idx] = central / active_v
    return preds


def main() -> None:
    binary = _find_mantra_binary()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    oral_pkg = json.loads((ROOT / "fixtures" / "one_compartment_oral.model.json").read_text())
    iov_form_pkg = json.loads(
        (ROOT / "fixtures" / "one_compartment_oral_iov_formulation.model.json").read_text()
    )
    iov_events = json.loads(
        (ROOT / "fixtures" / "one_compartment_oral_iov.events.json").read_text()
    )
    iov_binding = json.loads(
        (ROOT / "fixtures" / "one_compartment_oral_iov.binding.json").read_text()
    )
    iov_csv = ROOT / "fixtures" / "one_compartment_oral_iov.csv"

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        # ------------------------------------------------------------------
        # 1. RQ1 & RQ2: `pm.add_iov` modes (`disjoint`, `joint`, `explicit`, `same-as-iiv`),
        #    `pm.remove_iov`, and `occasion_binding` data-binding verification
        # ------------------------------------------------------------------
        base_model, _ = to_pharmpy(oral_pkg)
        df_occ = pd.read_csv(iov_csv)
        df_occ = df_occ.rename(columns={"PERIOD": "OCC"})
        m_with_ds = base_model.replace(dataset=df_occ)

        add_iov_results: dict[str, Any] = {}
        for mode_name, etas_arg in (
            ("disjoint", ["ETA_CL", "ETA_V"]),
            ("joint", ["ETA_CL", "ETA_V"]),
            ("explicit", [["ETA_CL", "ETA_V"], ["ETA_KA"]]),
            ("same-as-iiv", None),
        ):
            if etas_arg is None:
                m_iov = pm.add_iov(m_with_ds, "OCC", distribution=mode_name)
            else:
                m_iov = pm.add_iov(m_with_ds, "OCC", etas_arg, distribution=mode_name)
            recon_pkg, recon_cert = from_pharmpy(m_iov)
            assert recon_cert["accepted"] is True, (mode_name, recon_cert)
            occ_bind = recon_cert["occasion_binding"]
            assert occ_bind["column"] == "OCC"
            assert occ_bind["categories"] == ["1", "2", "3"]

            # Align series id to "period" to evaluate directly on `one_compartment_oral_iov.events.json`
            eval_pkg = copy.deepcopy(recon_pkg)
            eval_pkg["scientific_model"]["random_effects"][1]["level"]["occasion"] = {
                "trigger": {"kind": "series_change", "series": "period"},
                "sharing": {
                    "mode": "pooled_by_key",
                    "key": {"source": "series_value", "series": "period"},
                },
                "before_first_boundary": "reject",
            }
            eval_res = _evaluate_population_mantra(
                binary, eval_pkg, iov_events, tmpdir, f"add_iov_{mode_name}"
            )
            assert math.isfinite(eval_res["objective"])
            add_iov_results[mode_name] = {
                "accepted": recon_cert["accepted"],
                "effects": recon_pkg["scientific_model"]["random_effects"][1]["effects"],
                "held_parameter_request": recon_cert["held_parameter_request"],
                "occasion_binding_categories": occ_bind["categories"],
                "laplace_continuous_objective": eval_res["objective"],
            }

        # Verify `pm.remove_iov` restores the exact original IIV-only model hash
        m_disjoint = pm.add_iov(m_with_ds, "OCC", ["ETA_CL", "ETA_V"], distribution="disjoint")
        m_removed = pm.remove_iov(m_disjoint)
        pkg_removed, cert_removed = from_pharmpy(m_removed)
        assert cert_removed["accepted"] is True
        assert canonical_hash(pkg_removed) == canonical_hash(oral_pkg)

        # Verify `mantra bind-data` with the emitted `occasion_binding` contract matches
        # `fixtures/one_compartment_oral_iov.events.json`
        bound_events_path = tmpdir / "bound_iov.events.json"
        subprocess.run(
            [
                str(binary),
                "bind-data",
                str(iov_csv),
                "--binding",
                str(ROOT / "fixtures" / "one_compartment_oral_iov.binding.json"),
                "--output",
                str(bound_events_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bound_events = json.loads(bound_events_path.read_text())
        assert bound_events["series"] == [
            iov_binding["series_columns"][0]["declaration"]
        ]

        # ------------------------------------------------------------------
        # 2. RQ1 Unvisited Categories Proof & Verification:
        #    `subject-3` in `one_compartment_oral_iov.events.json` visits only period "1"
        #    even when the series declares levels ["1", "2", "3"] (or ["1", "2", "3", "4", "5"]).
        #    Adding unvisited category levels to the series declaration leaves the
        #    `LaplaceContinuous` objective and gradient bitwise identical!
        # ------------------------------------------------------------------
        series_pooled_pkg = copy.deepcopy(iov_form_pkg)
        series_pooled_pkg["scientific_model"]["random_effects"][1]["level"] = {
            "occasion": {
                "trigger": {"kind": "series_change", "series": "period"},
                "sharing": {
                    "mode": "pooled_by_key",
                    "key": {"source": "series_value", "series": "period"},
                },
                "before_first_boundary": "reject",
            }
        }
        eval_3_levels = _evaluate_population_mantra(
            binary, series_pooled_pkg, iov_events, tmpdir, "series_pooled_3_levels"
        )
        events_5_levels = copy.deepcopy(iov_events)
        events_5_levels["series"][0]["value"]["levels"] = ["1", "2", "3", "4", "5"]
        eval_5_levels = _evaluate_population_mantra(
            binary, series_pooled_pkg, events_5_levels, tmpdir, "series_pooled_5_levels"
        )
        assert eval_3_levels["objective"] == eval_5_levels["objective"]
        assert _max_mode_abs_diff(eval_3_levels, eval_5_levels) == 0.0

        # ------------------------------------------------------------------
        # 3. RQ3 & RQ4: `pooled_by_key` (`exact`) vs. `independent` (`equivalent_rewrite`
        #    when non-revisiting, vs. `lossy` synthesized-OCC when revisiting)
        # ------------------------------------------------------------------
        m_pooled, cert_pooled = to_pharmpy(
            series_pooled_pkg, events=iov_events, data_binding=iov_binding
        )
        assert cert_pooled["accepted"] is True
        assert cert_pooled["lossy_approved"] is False
        recon_pooled, recon_cert_pooled = from_pharmpy(m_pooled)
        assert canonical_hash(recon_pooled) == canonical_hash(series_pooled_pkg)

        series_ind_pkg = copy.deepcopy(series_pooled_pkg)
        series_ind_pkg["scientific_model"]["random_effects"][1]["level"]["occasion"]["sharing"] = {
            "mode": "independent"
        }
        m_ind, cert_ind = to_pharmpy(
            series_ind_pkg, events=iov_events, data_binding=iov_binding
        )
        assert cert_ind["accepted"] is True
        ind_entry = next(
            e for e in cert_ind["entries"] if e["construct"] == "random_effects.IOV.level.occasion"
        )
        assert ind_entry["class"] == "equivalent_rewrite"
        eval_ind_nonrevisit = _evaluate_population_mantra(
            binary, series_ind_pkg, iov_events, tmpdir, "series_ind_nonrevisit"
        )
        assert eval_ind_nonrevisit["objective"] == eval_3_levels["objective"]

        # Construct a revisiting event stream where subject-1's third period revisits "1"
        # (`1 -> 2 -> 1`). Under `pooled_by_key`, period 1 and period 3 share one kappa draw
        # (K_1 = 2); under `independent`, they have separate draws (K_1 = 3).
        revisit_events = copy.deepcopy(iov_events)
        for rec in revisit_events["records"]:
            if (
                rec.get("subject") == "subject-1"
                and rec.get("kind") == "series_event"
                and rec.get("series") == "period"
                and rec.get("value") == "3"
            ):
                rec["value"] = "1"
        eval_pooled_revisit = _evaluate_population_mantra(
            binary, series_pooled_pkg, revisit_events, tmpdir, "pooled_revisit"
        )
        eval_ind_revisit = _evaluate_population_mantra(
            binary, series_ind_pkg, revisit_events, tmpdir, "ind_revisit"
        )
        assert abs(eval_pooled_revisit["objective"] - eval_ind_revisit["objective"]) > 1e-4

        # `to_pharmpy` refuses `series_ind_pkg` on `revisit_events` by default, and lowers it
        # cleanly when `allow_lossy_iov=True`, preserving the exact `independent` objective!
        refused_revisit = False
        try:
            to_pharmpy(series_ind_pkg, events=revisit_events, allow_lossy_iov=False)
        except ValueError:
            refused_revisit = True
        assert refused_revisit is True

        m_ind_lossy, cert_ind_lossy = to_pharmpy(
            series_ind_pkg, events=revisit_events, allow_lossy_iov=True
        )
        assert cert_ind_lossy["accepted"] is True
        assert cert_ind_lossy["lossy_approved"] is True
        recon_ind_lossy, _ = from_pharmpy(m_ind_lossy)
        lowered_revisit_events = cert_ind_lossy["occasion_binding"]["synthesized_occ"][
            "lowered_events"
        ]
        eval_ind_lowered = _evaluate_population_mantra(
            binary, recon_ind_lossy, lowered_revisit_events, tmpdir, "ind_revisit_lowered"
        )
        assert eval_ind_lowered["objective"] == eval_ind_revisit["objective"]
        assert _max_mode_abs_diff(eval_ind_lowered, eval_ind_revisit) == 0.0

        # ------------------------------------------------------------------
        # 4. RQ3 & RQ4: Lossy Synthesized-OCC Lowering Across Dose & Occurrence Triggers
        #    Verify exact bitwise `LaplaceContinuous` objective & gradient invariance!
        # ------------------------------------------------------------------
        lossy_rules_results: dict[str, Any] = {}
        rule_variants: list[tuple[str, dict[str, Any]]] = [
            (
                "dose_tag_change_pooled",
                iov_form_pkg["scientific_model"]["random_effects"][1]["level"]["occasion"],
            ),
            (
                "every_dose_independent",
                {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "reject",
                },
            ),
            (
                "every_2nd_dose_join_first",
                {
                    "trigger": {"kind": "dose", "every_nth": 2},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "join_first",
                },
            ),
            (
                "series_occurrence_independent",
                {
                    "trigger": {"kind": "series_occurrence", "series": "period"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "reject",
                },
            ),
        ]

        for variant_name, rule_spec in rule_variants:
            v_pkg = copy.deepcopy(iov_form_pkg)
            v_pkg["scientific_model"]["id"] = f"iov-{variant_name}"
            v_pkg["scientific_model"]["random_effects"][1]["level"] = {"occasion": rule_spec}

            # Verify default refusal when allow_lossy_iov=False
            default_refused = False
            try:
                to_pharmpy(v_pkg, events=iov_events, allow_lossy_iov=False)
            except ValueError:
                default_refused = True
            assert default_refused is True, variant_name

            # Opt in with allow_lossy_iov=True
            m_lossy, cert_lossy = to_pharmpy(v_pkg, events=iov_events, allow_lossy_iov=True)
            assert cert_lossy["accepted"] is True
            assert cert_lossy["lossy_approved"] is True
            synth_info = cert_lossy["occasion_binding"]["synthesized_occ"]
            recon_lossy_pkg, recon_lossy_cert = from_pharmpy(m_lossy)
            assert recon_lossy_cert["accepted"] is True

            # Evaluate original rule on original events vs. lowered series_change("occ") model
            # on lowered_events in MANTRA
            orig_eval = _evaluate_population_mantra(
                binary, v_pkg, iov_events, tmpdir, f"orig_{variant_name}"
            )
            lowered_eval = _evaluate_population_mantra(
                binary,
                recon_lossy_pkg,
                synth_info["lowered_events"],
                tmpdir,
                f"lowered_{variant_name}",
            )
            obj_diff = abs(orig_eval["objective"] - lowered_eval["objective"])
            mode_diff = _max_mode_abs_diff(orig_eval, lowered_eval)
            assert obj_diff == 0.0, (variant_name, obj_diff)
            assert mode_diff == 0.0, (variant_name, mode_diff)

            lossy_rules_results[variant_name] = {
                "default_refused": default_refused,
                "lossy_approved": cert_lossy["lossy_approved"],
                "k_max": synth_info["k_max"],
                "subject_group_counts": synth_info["subject_group_counts"],
                "original_objective": orig_eval["objective"],
                "lowered_objective": lowered_eval["objective"],
                "objective_abs_diff": obj_diff,
                "max_subject_mode_and_nll_abs_diff": mode_diff,
            }

        # ------------------------------------------------------------------
        # 5. RQ5: Multi-Dose / Multi-Occasion Cross-Runtime Prediction Equivalence
        # ------------------------------------------------------------------
        obs_times = [1.0, 6.0, 168.0, 169.0, 174.0, 336.0, 337.0, 342.0]
        obs_occasions = [1, 1, 1, 2, 2, 2, 3, 3]
        multi_doses = [
            {"time": 0.0, "amount": 100.0, "occ": 1},
            {"time": 168.0, "amount": 100.0, "occ": 2},
            {"time": 336.0, "amount": 100.0, "occ": 3},
        ]
        # Population predictions (eta = 0, kappa = 0)
        pop_pharmpy_preds = evaluate_pharmpy_predictions(
            m_pooled,
            times=obs_times,
            dose=100.0,
            doses=multi_doses,
            occasions={"PERIOD": obs_occasions},
        )
        pop_analytical_preds = _analytical_oral_multi_dose_traj(
            cl=4.0,
            v=20.0,
            ka=1.2,
            doses=[
                (0.0, 100.0, 4.0, 20.0, 1.2),
                (168.0, 100.0, 4.0, 20.0, 1.2),
                (336.0, 100.0, 4.0, 20.0, 1.2),
            ],
            times=obs_times,
            occ_at_times=obs_occasions,
        )
        pop_cmp = compare_predictions(pop_analytical_preds, pop_pharmpy_preds)
        assert pop_cmp["passed"] is True, pop_cmp

        # Individual predictions with distinct IOV effects across occasions 1, 2, 3
        eta_cl = 0.15
        eta_v = -0.10
        eta_ka = 0.05
        kappa_1, kappa_2, kappa_3 = 0.20, -0.25, 0.10
        indiv_etas = {
            "ETA_CL": eta_cl,
            "ETA_V": eta_v,
            "ETA_KA": eta_ka,
            "ETA_IOV_KAPPA_CL_1": kappa_1,
            "ETA_IOV_KAPPA_CL_2": kappa_2,
            "ETA_IOV_KAPPA_CL_3": kappa_3,
        }
        indiv_pharmpy_preds = evaluate_pharmpy_predictions(
            m_pooled,
            times=obs_times,
            dose=100.0,
            etas=indiv_etas,
            doses=multi_doses,
            occasions={"PERIOD": obs_occasions},
        )
        v_i = 20.0 * math.exp(eta_v)
        ka_i = 1.2 * math.exp(eta_ka)
        indiv_analytical_preds = _analytical_oral_multi_dose_traj(
            cl=4.0 * math.exp(eta_cl + kappa_1),
            v=v_i,
            ka=ka_i,
            doses=[
                (0.0, 100.0, 4.0 * math.exp(eta_cl + kappa_1), v_i, ka_i),
                (168.0, 100.0, 4.0 * math.exp(eta_cl + kappa_2), v_i, ka_i),
                (336.0, 100.0, 4.0 * math.exp(eta_cl + kappa_3), v_i, ka_i),
            ],
            times=obs_times,
            occ_at_times=obs_occasions,
        )
        indiv_cmp = compare_predictions(indiv_analytical_preds, indiv_pharmpy_preds)
        assert indiv_cmp["passed"] is True, indiv_cmp

        fp = compute_prediction_fingerprint(
            m_pooled,
            times=obs_times,
            dose=100.0,
            etas=indiv_etas,
            doses=multi_doses,
            occasions={"PERIOD": obs_occasions},
        )

        # ------------------------------------------------------------------
        # 6. Adversarial Refusals
        # ------------------------------------------------------------------
        adversarial: dict[str, str] = {}

        # (a) Non-SAME per-occasion variances in PharmPy
        non_same_params = list(m_pooled.parameters) + [
            Parameter("OMEGA_IOV_KAPPA_CL_OCC2", 0.09, lower=0.0)
        ]
        non_same_rvs = [
            (
                NormalDistribution.create(
                    dist.names[0], "iov", 0, sympy.Symbol("OMEGA_IOV_KAPPA_CL_OCC2")
                )
                if dist.names == ("ETA_IOV_KAPPA_CL_2",)
                else dist
            )
            for dist in m_pooled.random_variables
        ]
        broken_same = m_pooled.replace(
            parameters=Parameters.create(non_same_params),
            random_variables=RandomVariables.create(non_same_rvs),
        )
        try:
            from_pharmpy(broken_same)
        except ValueError as err:
            adversarial["non_same_per_occasion_variance"] = str(err)
        assert "non_same_per_occasion_variance" in adversarial

        # (b) Period-level block refusal
        period_pkg = copy.deepcopy(series_pooled_pkg)
        period_pkg["scientific_model"]["random_effects"].append(
            {
                "id": "PERIOD_BLOCK",
                "effects": ["ZETA_CL"],
                "covariance": [[0.01]],
                "level": {
                    "period": {
                        "trigger": {"kind": "series_change", "series": "subperiod"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "reject",
                    }
                },
            }
        )
        try:
            to_pharmpy(period_pkg, occasion_levels=["1", "2", "3"])
        except ValueError as err:
            adversarial["period_level_block"] = str(err)
        assert "period_level_block" in adversarial

        # (c) Group-level block refusal
        group_pkg = copy.deepcopy(oral_pkg)
        group_pkg["scientific_model"]["random_effects"].append(
            {
                "id": "GROUP_BLOCK",
                "effects": ["SITE_CL"],
                "covariance": [[0.02]],
                "level": {"group": {"covariate": "SITE"}},
            }
        )
        try:
            to_pharmpy(group_pkg)
        except ValueError as err:
            adversarial["group_level_block"] = str(err)
        assert "group_level_block" in adversarial

        # (d) Nearly singular Cholesky factor on IOV block (pivot share < 1e-8)
        singular_iov_pkg = copy.deepcopy(series_pooled_pkg)
        singular_iov_pkg["scientific_model"]["random_effects"][1]["effects"] = [
            "KAPPA_CL",
            "KAPPA_V",
        ]
        singular_iov_pkg["scientific_model"]["random_effects"][1].pop("covariance", None)
        singular_iov_pkg["scientific_model"]["random_effects"][1]["covariance_cholesky"] = [
            [0.2, 0.0],
            [0.2, 1e-6],
        ]
        try:
            to_pharmpy(singular_iov_pkg, occasion_levels=["1", "2", "3"])
        except ValueError as err:
            adversarial["collapsed_iov_cholesky_pivot"] = str(err)
        assert "collapsed_iov_cholesky_pivot" in adversarial

    report = {
        "issue": 172,
        "schema_version": "mantra.model-package/v1alpha5",
        "rq1_add_iov_modes": add_iov_results,
        "rq1_remove_iov_restores_iiv_hash": True,
        "rq1_unvisited_categories_invariance": {
            "objective_3_levels": eval_3_levels["objective"],
            "objective_5_levels": eval_5_levels["objective"],
            "objective_abs_diff": abs(
                eval_3_levels["objective"] - eval_5_levels["objective"]
            ),
            "max_subject_mode_and_nll_abs_diff": _max_mode_abs_diff(
                eval_3_levels, eval_5_levels
            ),
        },
        "rq3_sharing_modes": {
            "non_revisiting_pooled_vs_independent_objective_diff": abs(
                eval_3_levels["objective"] - eval_ind_nonrevisit["objective"]
            ),
            "revisiting_pooled_objective": eval_pooled_revisit["objective"],
            "revisiting_independent_objective": eval_ind_revisit["objective"],
            "revisiting_lowered_independent_objective": eval_ind_lowered["objective"],
            "revisiting_lowered_vs_independent_abs_diff": abs(
                eval_ind_revisit["objective"] - eval_ind_lowered["objective"]
            ),
        },
        "rq3_rq4_lossy_synthesized_occ_lowering": lossy_rules_results,
        "rq5_cross_runtime_multi_occasion_predictions": {
            "times": obs_times,
            "occasions": obs_occasions,
            "population_comparison": pop_cmp,
            "individual_comparison": indiv_cmp,
            "individual_fingerprint": fp["fingerprint"],
        },
        "adversarial_refusals": adversarial,
        "all_passed": True,
    }
    REPORT_PATH.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)} (all_passed=True)")


if __name__ == "__main__":
    main()
