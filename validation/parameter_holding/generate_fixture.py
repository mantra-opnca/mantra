#!/usr/bin/env python3
"""Generate the simulate-estimate population for the held-parameter worked example (issue #199).

Three separate, properly-matched comparisons, all sharing one 60-subject population simulated
from one `truth.model.json` (CL, V, Ka structural; ETA_CL, ETA_V diagonal IIV; combined residual
error):

1. **Held structural parameter (Ka)**, the issue's own headline example ("fix KA while fitting
   CL/V/IIV covariance/residual error"). Compared against an *independently reduced* model where
   Ka is a literal constant, not a fitted parameter at all -- a genuinely valid oracle here,
   because a structural parameter has no distribution: holding it and hardcoding it are the same
   operation. `initial_reduced.model.json` keeps the *same* 2-eta free Omega structure as the held
   and all-free variants, so the only difference across all three is whether/how Ka is fitted.

2. **Held Omega group (ETA_CL's own variance, nonzero)**. There is deliberately *no* grammar-
   reduction oracle for this case: holding a nonzero Omega entry does not make its eta
   deterministic (only the held-*zero* boundary case does, see #3) -- each subject's own ETA_CL
   still genuinely varies around the held population variance, contributing real between-subject
   variability, so "drop the eta from the grammar" would silently change the estimation problem
   (an earlier version of this script made exactly that mistake; it's not a subtle point, so it's
   spelled out in `README.md` too). The only valid comparison is against the all-free control,
   checked for the held cell staying byte-identical.

3. **Held-*zero* Omega group**. Here the eta genuinely is deterministic, so the grammar-reduction
   oracle *is* valid: `truth_zero_reduced.model.json` drops ETA_CL from the grammar entirely, and
   `truth_zero.model.json` holds its variance at exactly `0.0` -- predictions agree to floating-
   point precision (~1e-15), not necessarily bit-for-bit: the masked-2-eta path and the genuinely-
   1-eta path are different computational routes to the same math (different AD graphs, different
   Newton search trajectories), so exact bitwise equality isn't the right bar the way it is for,
   say, a replica cell's value in `same` (issues #98/#186), which really is a copy of the same
   float. Population-level *fitting* of a held-zero model is explicitly out of scope (see
   `crates/mantra-model/src/held.rs`'s `reject_held_zero_omega`), so this pair is only exercised
   through `evaluate-population`/`simulate`, never `mantra fit`.
"""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "parameter_holding" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260923
SUBJECTS = 60
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
# Perturbed starting point shared by every variant, so a difference in the fitted result is
# attributable only to what each variant holds or drops -- never a different starting point.
INITIAL = {"CL": 3.6, "V": 18.0, "Ka": 1.0, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
# effects order: ETA_CL, ETA_V.
OMEGA_TRUTH = [[0.09, 0.0], [0.0, 0.16]]
OMEGA_INITIAL = [[0.07, 0.0], [0.0, 0.13]]


def full_package(identifier, values, omega):
    """The full (CL, V, Ka; ETA_CL, ETA_V) model -- truth, the held-Ka variant, and the all-free
    control. A held value, once a `held-request.json` is applied downstream, is always read from
    this same declared model -- the request never carries a second copy of the number."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": values["Ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_V"],
                "covariance": omega,
            }],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": "parameter_holding_worked_example"},
    }


def ka_reduced_package(identifier, values, omega):
    """Comparison #1's oracle: Ka removed from the grammar entirely (a literal constant in
    `Ka_i`'s expression, not a `parameters` entry) -- *nothing else changes*: both etas stay free,
    identical Omega shape to `full_package`. The valid independently-reduced-model comparison for
    a held *structural* parameter."""
    package = full_package(identifier, values, omega)
    package["scientific_model"]["parameters"] = [
        p for p in package["scientific_model"]["parameters"] if p["id"] != "Ka"
    ]
    package["scientific_model"]["individual_parameters"][2] = {
        "id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "constant", "value": values["Ka"]},
    }
    package["extensions"]["validation_role"] = "parameter_holding_independently_reduced_ka_oracle"
    return package


def eta_cl_dropped_package(identifier, values, eta_v_variance):
    """Comparison #3's oracle: ETA_CL dropped from the grammar entirely (CL_i has no random
    effect at all) -- the valid comparison for a held-*zero* Omega group, where the eta really is
    deterministic. Not reused for comparison #2 (held-*nonzero* Omega): see the module docstring
    for why that would silently change the estimation problem instead of matching it."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": values["Ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_V"], "covariance": [[eta_v_variance]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL"}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": "parameter_holding_held_zero_reduced_oracle"},
    }


HELD_KA_REQUEST = {
    "schema_version": "mantra.held-parameter-request/v1alpha1",
    "held": [{"kind": "parameter", "id": "Ka"}],
}
HELD_OMEGA_REQUEST = {
    "schema_version": "mantra.held-parameter-request/v1alpha1",
    "held": [{"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_CL"]}],
}
HELD_ZERO_REQUEST = HELD_OMEGA_REQUEST  # identical shape; `zero` is inferred from the declared 0.0


def events_template():
    records = []
    source_row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"paramhold-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": source_row, "kind": "dose", "administration": "extravascular", "amount": 100.0})
        source_row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def main():
    truth = full_package("parameter-holding-truth", TRUTH, OMEGA_TRUTH)
    initial_held_ka = full_package("parameter-holding-initial-held-ka", INITIAL, OMEGA_INITIAL)
    initial_all_free = full_package("parameter-holding-initial-all-free", INITIAL, OMEGA_INITIAL)
    initial_reduced_ka = ka_reduced_package("parameter-holding-initial-reduced-ka", INITIAL, OMEGA_INITIAL)
    # Comparison #2's held-Omega variant starts Ka at its *true* value (never held here) so the
    # comparison isolates the Omega hold alone; only ETA_CL's variance is held, at the truth's own
    # 0.09, matching what a correctly-specified hold (not a wrong one) looks like.
    initial_held_omega = full_package(
        "parameter-holding-initial-held-omega",
        {**INITIAL, "Ka": TRUTH["Ka"]},
        [[OMEGA_TRUTH[0][0], 0.0], [0.0, OMEGA_INITIAL[1][1]]],
    )
    # The all-free control for comparison #2: identical starting point to `initial_held_omega`
    # (Ka at truth, ETA_CL's variance at truth, ETA_V's variance perturbed), but nothing held --
    # isolates exactly what holding ETA_CL's variance changes.
    initial_omega_all_free = full_package(
        "parameter-holding-initial-omega-all-free",
        {**INITIAL, "Ka": TRUTH["Ka"]},
        [[OMEGA_TRUTH[0][0], 0.0], [0.0, OMEGA_INITIAL[1][1]]],
    )

    truth_zero = full_package("parameter-holding-truth-zero", TRUTH, [[0.0, 0.0], [0.0, 0.16]])
    truth_zero_reduced = eta_cl_dropped_package("parameter-holding-truth-zero-reduced", TRUTH, 0.16)

    for name, value in (
        ("truth.model.json", truth),
        ("initial_held_ka.model.json", initial_held_ka),
        ("initial_all_free.model.json", initial_all_free),
        ("initial_reduced_ka.model.json", initial_reduced_ka),
        ("initial_held_omega.model.json", initial_held_omega),
        ("initial_omega_all_free.model.json", initial_omega_all_free),
        ("truth_zero.model.json", truth_zero),
        ("truth_zero_reduced.model.json", truth_zero_reduced),
    ):
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    (FIXTURES / "held-ka-request.json").write_bytes((json.dumps(HELD_KA_REQUEST, indent=2) + "\n").encode())
    (FIXTURES / "held-omega-request.json").write_bytes((json.dumps(HELD_OMEGA_REQUEST, indent=2) + "\n").encode())
    (FIXTURES / "held-zero-request.json").write_bytes((json.dumps(HELD_ZERO_REQUEST, indent=2) + "\n").encode())

    template = events_template()
    template_path = FIXTURES / "template.events.json"
    simulation_path = FIXTURES / "simulation.json"
    template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    subprocess.run([
        "cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", "simulate",
        str(FIXTURES / "truth.model.json"), str(template_path), "--replicates", "1",
        "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
    ], cwd=ROOT, check=True)
    simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}
    records = template["records"]
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    (FIXTURES / "population.events.json").write_bytes((json.dumps({**template, "records": records}, indent=2) + "\n").encode())
    template_path.unlink()
    simulation_path.unlink()
    print(f"wrote {SUBJECTS}-subject parameter-holding fixture")


if __name__ == "__main__":
    main()
