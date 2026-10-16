#!/usr/bin/env python3
"""Render the two numbers-bearing paragraphs of `validation/model_composition/README.md` that sit outside
the blocks `model_composition_evidence.py` owns (issue #174), from `reports/step_traces.json` and
`reports/lowering_oracle.json`. The sequential-recovery prose is asserted by
`verify_model_composition.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_model_composition.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402


def sig(value):
    return f"{value:.2e}".replace("e-0", "e-").replace("e+0", "e+")


def step_norm_block(steps, lowering):
    default = steps["defaults"]
    rows = [r for r in steps["tolerance"] if r["atol"] == default["atol"]]
    smallest = min(rows, key=lambda r: r["amount_scale"])
    worst = min(
        (r for r in lowering["rows"] if r.get("smallest_prediction_at_modes") is not None),
        key=lambda r: r["smallest_prediction_at_modes"],
    )
    reading = worst["smallest_prediction_at_modes"]
    orders = math.log10(default["atol"] / reading)
    return (
        "Because the tolerance is per component, a state's relative accuracy is governed by `rtol` until\n"
        "that state approaches `atol`. Then it stops limiting the step, and fewer steps are taken. It does\n"
        f"not corrupt the other states. With the default `atol` of `{default['atol']:.0e}`, amounts scaled down by a factor of "
        f"`{smallest['amount_scale']:.0e}` (a peak amount of `{sig(smallest['peak_amount'])}`) keep the concentration within "
        f"`{sig(smallest['max_relative_error']['pk.CONC'])}` and the response within "
        f"`{sig(smallest['max_relative_error']['pd.RESP'])}`, against an `rtol` of `{default['rtol']:.0e}`. The one failure in this "
        f"page's evidence, section 2's time-to-event subject (`{worst['fixture']}`), read predictions of `{sig(reading)}`, "
        f"{orders:.1f} orders of magnitude below that `atol`. That is a state whose natural size is below the tolerance, "
        "and\nthe remedy that exists is to choose the state's units (amounts in ng rather than mg) or to tighten\n"
        "`--generic-ode-atol`. A per-state tolerance knob was therefore not added."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "model_composition"
    steps = json.loads((layer / "reports" / "step_traces.json").read_text())
    lowering = json.loads((layer / "reports" / "lowering_oracle.json").read_text())
    render(
        layer / "README.md",
        {"step-norm-reading": step_norm_block(steps, lowering)},
        args.check,
        "python3 validation/scripts/render_model_composition.py .",
    )


if __name__ == "__main__":
    main()
