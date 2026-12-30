"""Writes the committed fixtures of the causal exposure-response study (issue #281).

`validation/causal_er/fixtures/` holds, per scenario, the popPK package, a small observed trial
from the independent data-generating process (`causal_er_dgp.py`) and the request the paper's
g-formula is declared by, plus a report written by `mantra causal-er` on it (the schema check's
report fixture). The crate's integration tests read the same files.

Issue #338 adds `followups.*` (the dose-mediated process with a competing event and a log-normal
dose multiplier, the fixture of the dynamic, competing, censoring and doubly robust tests) and
`joint.*` (the continuous-time joint process, `causal_er_joint_dgp.py`: the joint and intervention
packages, a weak-PK trial and the joint route's request).

    uv run python3 validation/scripts/causal_er_fixtures.py .
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_joint_dgp as joint  # noqa: E402
import causal_er_models as models  # noqa: E402
import causal_er_requests as requests  # noqa: E402

SUBJECTS = 60
SEED = {"dose": 20261117, "pk": 20261118, "followups": 20261227, "followups_dr": 20261229, "joint": 20261228}
FOLLOWUPS_PARAM = dict(dgp.SCENARIOS["dose"], dose_lsd=0.4, comp_0=-3.0, comp_b=2.0)
FOLLOWUPS_DR_PARAM = dict(FOLLOWUPS_PARAM, dose_mode="titration", dose_b=0.4, dose_sd=0.45, dose_floor=0.1,
                          loading="steady_state", a_low=14.5, b0_lsd=0.1, cl0_lsd=0.05, v0_lsd=0.05, a_frac=1.0, alpha_e=0.5)
EXPOSURE_RULES = [
    {"id": "e2_hold", "kind": "exposure_rule", "baseline": 2.0, "threshold": 0.9, "comparison": "lt", "then": 0.0},
    {"id": "e2_step", "kind": "exposure_rule", "baseline": 2.0, "threshold": 0.9, "comparison": "lt", "then": 1.0},
]
DOSE_RULES = [
    {"id": "dose_hold", "kind": "dose_rule", "threshold": 0.9, "comparison": "lt", "then": "hold"},
    {"id": "dose_half", "kind": "dose_rule", "threshold": 0.9, "comparison": "lt", "then": 0.5},
]
SHIFTS = [{"id": "up", "kind": "shift", "delta": 0.1}, {"id": "down", "kind": "shift", "delta": -0.1}]
BIN_HALF_WIDTH = 0.6
BINS = [{"id": "bin1", "kind": "bin", "level": 1.0, "half_width": BIN_HALF_WIDTH},
        {"id": "bin15", "kind": "bin", "level": 1.5, "half_width": BIN_HALF_WIDTH}]
FOLLOWUPS_REGIMES = (*EXPOSURE_RULES, *DOSE_RULES, *SHIFTS, *BINS)


def followup_requests(draws=4):
    """The requests of the follow-up fixtures (issue #338), one per capability."""
    dr = dict(levels=(1.0, 1.5), draws=draws)
    return {
        "dynamic": requests.dynamic_request("dose", EXPOSURE_RULES, contrasts=(("e2_hold", "e2_step"),), draws=draws),
        "dose_rule": requests.dynamic_request("dose", DOSE_RULES, contrasts=(("dose_hold", "dose_half"),), draws=draws),
        "competing": requests.competing_request("dose", draws=draws),
        "competing_cde": requests.competing_request("dose", estimand="controlled_direct_effect", draws=draws),
        "censoring": requests.censoring_request("dose", log_odds_shifts=(-1.0, 0.0, 1.0), draws=draws),
        "aipw": requests.doubly_robust_request("dose", "aipw", BIN_HALF_WIDTH, contrasts=((1.0, 1.5),), **dr),
        "tmle": requests.doubly_robust_request("dose", "tmle", BIN_HALF_WIDTH, contrasts=((1.0, 1.5),), **dr),
        "tmle_shift": requests.doubly_robust_request("dose", "tmle", "shift", shifts=(("up", 0.1), ("down", -0.1)),
                                                     contrasts=(("down", "up"),), cross_fitting=2, draws=draws),
    }


def write(path, value, indent=2):
    path.write_bytes((json.dumps(value, indent=indent) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    root = Path(parser.parse_args().root)
    out = root / "validation/causal_er/fixtures"
    out.mkdir(parents=True, exist_ok=True)
    for scenario in ("dose", "pk"):
        rng = np.random.default_rng(SEED[scenario])
        pop = dgp.simulate(scenario, SUBJECTS, rng)
        write(out / f"{scenario}.model.json", models.model_package(scenario))
        write(out / f"{scenario}.events.json", dgp.events_document(pop), indent=None)
        write(out / f"{scenario}.request.json", requests.request(scenario, draws=4))
        truth = dgp.truth(pop)
        write(out / f"{scenario}.truth.json", {
            "scenario": scenario,
            "subjects": SUBJECTS,
            "levels": list(truth),
            "cumulative_risk": [list(map(float, v)) for v in truth.values()],
            "individual": {
                "cl0": pop.cl0.tolist(), "v0": pop.v0.tolist(), "b0": pop.b0.tolist(),
            },
        })
    rng = np.random.default_rng(SEED["followups"])
    pop = dgp.simulate("dose", SUBJECTS, rng, param=FOLLOWUPS_PARAM,
                       interventions=(None, *dgp.EXPOSURE_LEVELS, *FOLLOWUPS_REGIMES))
    write(out / "followups.model.json", models.model_package("dose"))
    write(out / "followups.events.json", dgp.events_document(pop), indent=None)
    # Dropout that depends on the observed biomarker (missing at random given the history): a
    # subject leaves after interval i with probability expit(-2.5 + 1.5 (1 - B_i)).
    b = pop.biomarker[0]
    leave = rng.random(b.shape) < 1.0 / (1.0 + np.exp(-(-2.5 + 1.5 * (1.0 - b))))
    leave[:, 0] = False
    follow = np.where(leave.any(axis=1), leave.argmax(axis=1), dgp.N_INTERVALS)
    write(out / "followups.censoring.events.json", dgp.events_document(pop, follow=follow), indent=None)
    for name, request in followup_requests().items():
        write(out / f"followups.{name}.request.json", request)
    truth = dgp.truth(pop)
    competing = dgp.truth_competing(pop)
    write(out / "followups.truth.json", {
        "scenario": "dose",
        "parameters": {k: v for k, v in FOLLOWUPS_PARAM.items()},
        "subjects": SUBJECTS,
        "arms": [str(k) for k in truth],
        "cumulative_risk": {str(k): list(map(float, v)) for k, v in truth.items()},
        "competing": {str(k): v for k, v in competing.items()},
        "bin_misses": {str(dgp.arm_key(level)): float(pop.bin_misses[arm].mean())
                       for arm, level in enumerate(pop.interventions) if dgp.arm_kind(level) == "bin"},
    })
    # The doubly robust fixtures: the dose titrated on the biomarker (issue #338), so the exposure's
    # conditional law is unimodal and the regular regimes' density ratios are defined.
    rng = np.random.default_rng(SEED["followups_dr"])
    pop = dgp.simulate("dose", SUBJECTS, rng, param=FOLLOWUPS_DR_PARAM,
                       interventions=(None, *dgp.EXPOSURE_LEVELS, *SHIFTS, *BINS))
    write(out / "followups_dr.events.json", dgp.events_document(pop), indent=None)
    truth = dgp.truth(pop)
    write(out / "followups_dr.truth.json", {
        "scenario": "dose",
        "parameters": {k: v for k, v in FOLLOWUPS_DR_PARAM.items()},
        "subjects": SUBJECTS,
        "arms": [str(k) for k in truth],
        "cumulative_risk": {str(k): list(map(float, v)) for k, v in truth.items()},
        "bin_misses": {str(dgp.arm_key(level)): float(pop.bin_misses[arm].mean())
                       for arm, level in enumerate(pop.interventions) if dgp.arm_kind(level) == "bin"},
    })
    rng = np.random.default_rng(SEED["joint"])
    trial = joint.simulate(SUBJECTS, rng)
    write(out / "joint.model.json", models.joint_package())
    write(out / "joint.intervention.model.json", models.joint_package(intervention=True))
    write(out / "joint.events.json", joint.events_document(trial, "weak", 1.0), indent=None)
    write(out / "joint.request.json", requests.joint_request("joint.intervention.model.json", draws=4))
    write(out / "joint.truth.json", {
        "subjects": SUBJECTS,
        "design": "weak",
        "parameters": dict(joint.PARAM),
        "cumulative_risk": {str(k): v for k, v in joint.truth_curve(trial, 1.0).items()},
    })


if __name__ == "__main__":
    main()
