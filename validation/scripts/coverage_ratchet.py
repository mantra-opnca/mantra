#!/usr/bin/env python3
"""The coverage floor and its ratchet (issue #174).

    coverage_ratchet.py ROOT                 fail when a crate is below its floor
    coverage_ratchet.py ROOT --update        raise each crate's floor to what the report measures
    coverage_ratchet.py ROOT --check-crates  fail when a crate under crates/ has no floor (`just check`)

`validation/coverage/floors.json` holds a line-coverage floor for every crate, never below
`MINIMUM` (90%, the floor the user chose at issue #174). The report is
`validation/coverage/reports/coverage.json`, written by `just coverage` (`coverage_summary.py`). A crate
passes when its measured line coverage is at least its floor less `SLACK` (a tenth of a point: one
refactor moves a few lines). `--update` only raises floors, so a gain is kept; a floor is lowered by
editing the file, which a reviewer sees. A crate in the report with no floor fails until `--update`
gives it one, so a new crate cannot start below the minimum.

`--check-crates` reads no report and builds nothing, so `just check` runs it (issue #324): every crate
directory with a `Cargo.toml` has a floor, or is listed under `no_executable_lines` with the reason it
has no line to measure. Three crates once landed with no floor because `just coverage` is not part of
`just check`; this catches the next one at the commit that adds it.
"""

import argparse
import json
import sys
from pathlib import Path

FLOORS = "validation/coverage/floors.json"
REPORT = "validation/coverage/reports/coverage.json"
MINIMUM = 90.0
SLACK = 0.1
NO_LINES = "no_executable_lines"


def workspace_crates(root):
    """The crate directories under `crates/`: each one with a `Cargo.toml` (`crates/support` has none)."""
    return sorted(path.parent.name for path in (root / "crates").glob("*/Cargo.toml"))


def unfloored(crates, floors):
    """The crates with neither a floor nor a stated reason to have none, and the listed reasons that
    name no crate (a crate renamed or removed)."""
    exempt = floors.get(NO_LINES, {})
    missing = [crate for crate in crates if crate not in floors["crates"] and crate not in exempt]
    stale = sorted(crate for crate in exempt if crate not in crates)
    return missing, stale


def unmeasured(report, floors):
    """The crates with a floor the report does not measure: a crate that lost its code, or one the
    run did not reach. Neither drops its floor quietly; a crate with no executable line left has its
    floor removed by hand, with the reason in the commit."""
    return sorted(crate for crate in floors["crates"] if crate not in report["crates"])


def check(report, floors):
    """The crates below their floor, as (crate, measured, floor) tuples, and the ones with no floor."""
    below, missing = [], []
    for crate, block in report["crates"].items():
        measured = block["lines"]["percent"]
        if crate not in floors["crates"]:
            missing.append(crate)
        elif measured < floors["crates"][crate] - SLACK - 1e-9:
            below.append((crate, measured, floors["crates"][crate]))
    return below, missing


def updated(report, floors):
    """Floors raised to the measurement (rounded down to a hundredth); never lowered, never under MINIMUM."""
    out = {crate: floors["crates"][crate] for crate in unmeasured(report, floors)}
    for crate, block in report["crates"].items():
        measured = int(block["lines"]["percent"] * 100) / 100
        out[crate] = max(MINIMUM, floors["crates"].get(crate, 0.0), measured)
    new = {"minimum": MINIMUM, "crates": dict(sorted(out.items()))}
    if NO_LINES in floors:
        new[NO_LINES] = floors[NO_LINES]
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--check-crates", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    path = root / FLOORS
    floors = json.loads(path.read_text()) if path.exists() else {"minimum": MINIMUM, "crates": {}}
    if arguments.check_crates:
        missing, stale = unfloored(workspace_crates(root), floors)
        for crate in missing:
            print(f"coverage: crate {crate} has no floor in {FLOORS}; run `just coverage` and "
                  f"`coverage_ratchet.py . --update`, or list it under `{NO_LINES}` with the reason")
        for crate in stale:
            print(f"coverage: `{NO_LINES}` names {crate}, which is not a crate under crates/")
        if missing or stale:
            sys.exit(1)
        return
    report = json.loads((root / REPORT).read_text())
    if arguments.update:
        new = updated(report, floors)
        under = [crate for crate, block in report["crates"].items() if block["lines"]["percent"] < MINIMUM]
        if under:
            sys.exit(f"coverage: below the {MINIMUM:g}% minimum, so no floor is raised to it: {', '.join(under)}")
        path.write_bytes((json.dumps(new, indent=1) + "\n").encode())
        print(f"coverage: floors written for {len(new['crates'])} crates")
        return
    below, missing = check(report, floors)
    minimum = [crate for crate, block in report["crates"].items() if block["lines"]["percent"] < floors.get("minimum", MINIMUM)]
    for crate, measured, floor in below:
        print(f"coverage: {crate} is at {measured:.2f}% lines, below its floor {floor:.2f}%")
    for crate in missing:
        print(f"coverage: {crate} has no floor; run `coverage_ratchet.py . --update`")
    for crate in minimum:
        print(f"coverage: {crate} is below the {floors.get('minimum', MINIMUM):g}% minimum")
    lost = unmeasured(report, floors)
    for crate in lost:
        print(f"coverage: {crate} has a floor but no measured line; remove its floor by hand if it has no code left")
    if below or missing or minimum or lost:
        sys.exit(1)
    print(f"coverage: every one of {len(report['crates'])} crates holds its floor")


if __name__ == "__main__":
    main()
