#!/usr/bin/env python3
"""The scripted replay of programmed networks (issue #447): writes the request and the proposals of
`validation/iwsp/fixtures/`, replays them with `mantra propose-effect replay`, and renders the
report. A smoke of the evaluator on synthetic subjects, never evidence that a programmed network is
a good covariate model."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import STAMP, readme_path, report_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "fixtures/one_compartment_oral.model.json"
EVENTS = ROOT / "fixtures/neural_covariate.events.json"
STUDY = ROOT / "validation/iwsp"
REQUEST = STUDY / "fixtures/replay.request.json"
PROPOSALS = STUDY / "fixtures/replay.proposals.json"
REPORT = Path(report_path(STUDY / "reports", "replay", "smoke"))
README = Path(readme_path(STUDY, "smoke"))

VISIBLE = ["s02", "s07", "s10", "s12", "s16", "s23"]
HIDDEN = ["s03", "s06", "s11", "s18", "s20", "s21"]


def request(parent_digest):
    subjects = [f"s{i:02d}" for i in range(1, 25)]
    return {
        "schema_version": "mantra.network-replay-request/v1alpha1",
        "parent_digest": parent_digest,
        "network": "SIZE",
        "call_sites": [{"kind": "individual_parameter", "id": "CL_i"}],
        "limits": {"layers": 2, "units": 3, "nonzero_slots": 6},
        "trials": 9,
        "split": {
            "train": [s for s in subjects if s not in VISIBLE + HIDDEN],
            "visible": VISIBLE,
            "hidden": HIDDEN,
        },
        "fit": {
            "parameters": ["CL", "V", "Ka"],
            "random_effect_blocks": ["IIV"],
            "max_iterations": 12,
        },
        "scoring": {
            "schema_version": "mantra.held-out-density-request/v1alpha1",
            "seed": 447,
            "effect_draws": 400,
            "proposal": {"kind": "student_t", "degrees_of_freedom": 4.0},
            "minimum_effective_sample_size": 50.0,
        },
        "selection": {"minimum_gain": 0.5, "tie_margin": 0.25},
    }


def tanh_of_weight(base, *, center=70.0, scale=15.0, weight=1.0, offset=1.0, gain=0.2):
    """`CL_i = CL * (offset + gain * tanh(weight * (WT - center) / scale)) * exp(ETA_CL)`."""
    return {
        "schema_version": "mantra.network-edit/v1alpha1",
        "base_digest": base,
        "action": "insert",
        "network": {
            "id": "SIZE",
            "inputs": [{"id": "WT", "unit": {"symbol": "kg"}, "center": center, "scale": scale}],
            "layers": [{"kind": "dense", "width": 1, "activation": "tanh",
                        "weights": [{"constant": weight}]}],
            "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "identity",
                         "offset": offset, "scale": gain}],
        },
        "calls": [{
            "site": {"kind": "individual_parameter", "id": "CL_i"},
            "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "network", "network": "SIZE", "output": "EFFECT",
                 "inputs": [{"op": "covariate", "id": "WT"}]},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
            ]},
        }],
        "reads": ["WT"],
    }


def proposals(base):
    def proposal(name, hypothesis, edit, units=1):
        return {
            "id": name,
            "hypothesis": hypothesis,
            "units": [{"layer": 1, "unit": u, "purpose": "bounded effect of body weight"}
                      for u in range(units)],
            "edit": edit,
        }

    unsupported = tanh_of_weight(base)
    unsupported["network"]["layers"][0]["activation"] = "sin"
    stale = tanh_of_weight("0" * 64)
    wide = tanh_of_weight(base)
    wide["network"]["layers"].insert(0, {
        "kind": "dense", "width": 4, "activation": "tanh",
        "weights": [{"constant": 1.0}] * 4})
    wide["network"]["layers"][1]["weights"] = [{"constant": 0.25}] * 4
    return {
        "schema_version": "mantra.network-proposals/v1alpha1",
        "proposals": [
            proposal("rising", "clearance rises with weight and levels off", tanh_of_weight(base)),
            proposal("rising-again", "the same function proposed twice", tanh_of_weight(base)),
            proposal("falling", "clearance falls with weight", tanh_of_weight(base, gain=-0.2)),
            proposal("sine", "an activation the grammar has none of", unsupported),
            proposal("stale", "made against another parent", stale),
            proposal("wide", "more units than the limits allow", wide),
            proposal("unscaled", "a factor of ten thousand that the clearance must undo",
                     tanh_of_weight(base, offset=1e4)),
            proposal("cliff", "clearance turns negative above every training weight",
                     tanh_of_weight(base, center=90.5, scale=0.1, offset=-1.0, gain=-2.0)),
            proposal("falling-more", "a larger fall with weight",
                     tanh_of_weight(base, gain=-0.4)),
            proposal("late", "past the budget", tanh_of_weight(base, gain=0.3)),
        ],
    }


def number(value, digits=3):
    return "" if value is None else f"{value:.{digits}f}"


def render(report):
    lines = [
        "# Programmed-network replay (smoke)",
        "",
        "Written by `validation/scripts/iwsp_replay.py` from `reports/replay_smoke.json`. Synthetic",
        "subjects and a script written, after a first look at these data, to reach every kind of",
        "outcome: a check that the evaluator runs, not evidence for any covariate effect.",
        "",
        "Table: what became of each trial. A gain is the visible subjects' summed",
        f"`{report['score_estimand']}` log density over the baseline's, in nats.",
        "",
        "| Trial | Proposal | Status | Nonzero slots | Gain (nats) |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for attempt in report["attempts"]:
        slots = attempt["nonzero_slots"]
        lines.append(
            f"| {attempt['attempt']} | {attempt['proposal']} | {attempt['status']} | "
            f"{'' if slots is None else slots} | {number(attempt['gain'])} |")
    choice = report["choice"]
    hidden = report["hidden"]
    lines += [
        "",
        f"Not attempted for want of budget: {', '.join(report['not_attempted']) or 'none'}.",
        f"Chosen: {choice['selected'] or 'the baseline'} ({choice['reason']}).",
        f"Hidden subjects, read once after the choice: gain {number(hidden['gain']) or 'none'} nats.",
        "",
        STAMP.format(mode="smoke"),
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=str(ROOT), help="this repository")
    parser.add_argument("--mantra", default=str(ROOT / "target/debug/mantra"))
    parser.add_argument("--check", action="store_true",
                        help="only hold the README to the committed report")
    args = parser.parse_args()
    if args.check:
        if README.read_text() != render(json.loads(REPORT.read_text())):
            sys.exit(f"{README} is not what {REPORT} renders to")
        return
    checked = subprocess.run([args.mantra, "model", "check", str(PARENT)], check=True,
                             capture_output=True, text=True)
    digest = json.loads(checked.stdout)["package_hash"]
    for path, value in [(REQUEST, request(digest)), (PROPOSALS, proposals(digest))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run([args.mantra, "propose-effect", "replay", str(PARENT), str(EVENTS),
                        str(REQUEST), str(PROPOSALS), "--journal", f"{scratch}/journal.ndjson",
                        "--output", str(REPORT)], check=True)
    README.write_bytes(render(json.loads(REPORT.read_text())).encode())


if __name__ == "__main__":
    main()
