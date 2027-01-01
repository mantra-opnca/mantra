#!/usr/bin/env python3
"""Hold the R/CLI parity README's claims (issue #43) to its report.

The page says the following, and this script asserts each claim against
`reports/r_cli_parity.json`:

- every `mantra` subcommand but `schema` has at least one case;
- every case is identical;
- every bundle names `mantra-r`, records the argv it ran, and verifies;
- the dispatch branches named in the page each have their case;
- the only keys masked are wall-clock times, and a `mantra model` case's `model`/`output` path keys.

    python3 validation/scripts/verify_r_cli_parity.py [ROOT]
"""

import argparse
import json
from pathlib import Path

BRANCHES = (
    "simulate (eta-zero template)",
    "simulate (stochastic)",
    "simulate (parameter uncertainty)",
    "evaluate-population (single-level)",
    "evaluate-population (occasion)",
    "evaluate-population (group)",
    "diagnostics (single-level)",
    "diagnostics (occasion)",
    "fit",
    "fit (occasion)",
    "fit (group, single tier)",
    "fit (group chain)",
    "fit (group and occasion)",
    "identifiability (pre-fit design)",
    "identifiability (post-fit)",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    report = json.loads((Path(args.root) / "validation" / "r_cli_parity" / "reports" / "r_cli_parity.json").read_text())
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    cases = report["cases"]
    ids = {case["id"] for case in cases}
    claim("every subcommand but schema and the interactive ones is covered", not report["uncovered_commands"])
    claim("schema is left out", "schema" not in report["commands"])
    claim("the interactive ui command is left out", "ui" not in report["commands"] and "ui" in report.get("left_out", ["schema", "ui"]))
    stateful = {"project init", "project add-model", "project add-data", "project new-step", "project submit",
                "project record-attempt", "project materialize", "project transform", "project compose",
                "project transfer", "project add-build"}
    claim("the project commands that write a store are left out by name",
          stateful <= set(report.get("left_out", [])) and not (stateful & set(report["commands"])))
    claim("the project commands that only read a store are in the matrix",
          {"project ls", "project show", "project verify", "project lineage", "project stale",
           "project extract"} <= ids)
    stateful_jobs = {"job submit", "job attach", "job cancel", "job reconcile"}
    claim("the job commands that write a job directory are left out by name",
          stateful_jobs <= set(report.get("left_out", [])) and not (stateful_jobs & set(report["commands"])))
    claim("the job commands that only read a directory are in the matrix", {"job list", "job status"} <= ids)
    claim("every case is identical", all(case["passed"] for case in cases))
    for branch in BRANCHES:
        claim(f"the {branch} case is in the matrix", branch in ids)
    bundles = [case["bundle"] for case in cases if case.get("bundle")]
    claim("some cases write a bundle", bool(bundles))
    claim("every R bundle names mantra-r", all(bundle["frontend"] == "mantra-r" for bundle in bundles))
    claim("every R bundle records the argv it ran", all(bundle["argv_recorded"] for bundle in bundles))
    claim("every R bundle verifies", all(bundle["r_bundle_valid"] for bundle in bundles))
    # A `mantra model` case edits a fixture into each side's own directory, so the two keys that
    # name those paths (`model`, `output`, and the `next`/`repair` commands of a draft's status, which
    # name the file to edit; issue #336) differ by construction and are masked; `frem construct`
    # writes its package into each side's own directory the same way (`package`), and `plot render`
    # and `plot frames` their figures (`output`). A `mantra document` leaf (issue #384) edits each
    # side's own copy of a draft or writes its own export, so its `draft` and `output`, and the
    # `next`/`repair` commands naming that draft, are masked the same way; `propose-effect folds`
    # (issue #227) names the fold files it writes into each side's own directory
    # (`training_events`). Nothing else is.
    own_path_keys = lambda command: (
        ("model", "output", "next", "repair") if command.startswith("model ")
        else ("draft", "output", "next", "repair") if command.startswith("document ")
        else ("package",) if command == "frem construct"
        else ("training_events",) if command == "propose-effect folds"
        else ("output",) if command in ("plot render", "plot frames")
        else ()
    )
    # `benchmark-fit` (issue #86) reports wall-clock times, and the statistics computed from them: the
    # spread of the attempts' times, the speedup and the efficiency. They are wall-clock keys too, so
    # they are named here, for that command alone.
    benchmark_timing_keys = {"min", "q1", "median", "q3", "max", "speedup_vs_one_thread", "parallel_efficiency"}

    def wall_clock_key(command, key):
        if command == "benchmark-fit" and (key.endswith("seconds") or key in benchmark_timing_keys):
            return True
        return key == "wall_seconds" or key.endswith("_wall_seconds")

    claim("only wall-clock keys, a case's own output-path keys and the build's features and surface are masked",
          all(wall_clock_key(case["command"], key) or key in own_path_keys(case["command"])
              or (case["command"] == "commands" and key in ("features", "surface"))
              for case in cases for key in case["volatile_keys_removed"]))
    claim("the only commands the binary has and R lacks are those of `mantra dsl`",
          all(case["command"] == "commands" and name.split(" ")[0] == "dsl"
              for case in cases for name in case.get("binary_only_commands", [])))
    claim("the only arguments the binary has and R lacks are the two that keep a document's build",
          all(case["command"] == "commands" and name in ("fit --build-record", "fit --keep-source")
              for case in cases for name in case.get("binary_only_arguments", [])))
    if failures:
        raise SystemExit("r_cli_parity claims that do not hold:\n  " + "\n  ".join(failures))
    print(f"r_cli_parity: {len(cases)} cases, all claims hold")


if __name__ == "__main__":
    main()
