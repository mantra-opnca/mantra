#!/usr/bin/env python3
"""Issue #17, stage 2: wall time of fits before and after per-subject work stopped being repeated.

Stage 2 changes nothing a fit computes: a subject's covariate binding shares the compiled plan
instead of copying it, what the plan reads is scanned once per plan instead of on every bind, and
the perturbed plans a finite difference evaluates are built once per evaluation instead of once
per subject.
This script measures what that did to wall time against the build of a baseline revision (the last
commit of stage 1), per model kind and per thread request, with the method of
`execution_layer_timing.py`: both builds interleaved on this machine, medians with the raw samples
kept, and the two builds' outputs compared so a row cannot be faster by computing something else.

Under a thread request the ambient pool of both builds is held to the request as well. The
baseline's occasion fits mapped their objective's subjects outside every region, on every core
whatever `--threads` said (README section 6), and a one-thread row must compare one thread with
one thread.

Run it on an idle machine.

Usage: execution_prepared_timing.py ROOT BASELINE_REV [REPORT_NAME]
Writes ROOT/validation/execution/reports/REPORT_NAME (default execution_prepared_timing.json). A
second report name measures one step of the stage against the commit before it, on the same
commands.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from execution_layer_timing import measure, write_report  # noqa: E402

BASIC = "validation/basic/fixtures"
COVARIATE = "validation/covariates/fixtures"
CATEGORICAL = "validation/categorical_covariates/fixtures"
LARGE = "validation/large_scale/fixtures"
GEOMETRIC = "validation/geometric_uncertainty/fixtures"
OCCASION = "validation/iov_lumped_eta/fixtures"
NESTED = "validation/nested_random_effects/fixtures"
SCALING = "validation/optimizer_scaling/fixtures"

# name -> (what the model binds per subject, arguments, thread requests, repetitions).
CASES = {
    "fit, numeric covariate, 60 subjects": (
        "numeric covariate values",
        ["fit", f"{COVARIATE}/initial_covariate.model.json", f"{COVARIATE}/population.events.json",
         "--no-uncertainty"],
        [None, 1, 4, 8], 7),
    "fit, categorical covariate, 60 subjects": (
        "a categorical level, by rewriting the expressions that read it",
        ["fit", f"{CATEGORICAL}/initial_sex_categorical_ocl.model.json",
         f"{CATEGORICAL}/population_sex.events.json", "--no-uncertainty"],
        [None, 1, 8], 7),
    "fit, marker covariate": (
        "whether a marker series has occurred",
        ["fit", f"{CATEGORICAL}/initial_marker_aware.model.json",
         f"{CATEGORICAL}/population_marker.events.json", "--no-uncertainty"],
        [None, 1, 8], 7),
    "fit, series-backed categorical covariate": (
        "a categorical level that changes in time",
        ["fit", f"{CATEGORICAL}/initial_form_step_forward.model.json",
         f"{CATEGORICAL}/population_form.events.json", "--no-uncertainty"],
        [None, 1, 8], 7),
    "fit-occasion, 50 subjects": (
        "nothing",
        ["fit-occasion", f"{OCCASION}/initial_occasion.model.json",
         f"{OCCASION}/population.events.json", "--no-uncertainty", "--max-iterations", "20"],
        [None, 1, 4, 8], 5),
    "fit-occasion with a period block, 8 subjects": (
        "nothing",
        ["fit-occasion", f"{NESTED}/one_compartment_period_recovery.model.json",
         f"{NESTED}/one_compartment_period_recovery.events.json", "--no-uncertainty",
         "--max-iterations", "300"],
        [None, 1, 8], 5),
    "fit, no covariate, 8 subjects": (
        "nothing",
        ["fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
         "--no-uncertainty"],
        [None, 1, 8], 7),
    "fit, no covariate, 48 subjects": (
        "nothing",
        ["fit", f"{GEOMETRIC}/positive_initial.model.json", f"{GEOMETRIC}/population.events.json",
         "--no-uncertainty"],
        [None, 1, 8], 7),
    "fit, two compartments, 16 subjects": (
        "nothing",
        ["fit", f"{SCALING}/tier4_2cmt_mammillary_initial.model.json",
         f"{SCALING}/tier4_2cmt_mammillary.events.json", "--no-uncertainty",
         "--max-iterations", "10"],
        [None, 1, 8], 5),
    "fit, three compartments, 16 subjects": (
        "nothing",
        ["fit", f"{SCALING}/tier5_3cmt_mammillary_initial.model.json",
         f"{SCALING}/tier5_3cmt_mammillary.events.json", "--no-uncertainty",
         "--max-iterations", "10"],
        [None, 1, 8], 5),
    "fit, no covariate, 300 subjects": (
        "nothing",
        ["fit", f"{LARGE}/sparse_multidose_study_initial.model.json",
         f"{LARGE}/sparse_multidose_study.events.json", "--no-uncertainty",
         "--max-iterations", "10"],
        [None, 1, 8], 3),
}


def main():
    root = Path(sys.argv[1]).resolve()
    baseline_rev, rows = measure(
        root, sys.argv[2],
        {name: (arguments, requests, repetitions)
         for name, (_, arguments, requests, repetitions) in CASES.items()},
        cap_ambient_pool=True)
    for row in rows:
        row["binds"] = CASES[row["case"]][0]
    name = sys.argv[3] if len(sys.argv) > 3 else "execution_prepared_timing.json"
    write_report(root, name, 2, baseline_rev, rows)


if __name__ == "__main__":
    main()
