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

A crate named under `needs_a_device`, with the reason, has code that runs only on hardware the measuring
machine may lack (issue #480): it is not held to the minimum, and its floor, what the tests reach without
the device, is still held and raised.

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
DEVICE = "needs_a_device"


def workspace_crates(root):
    """The crate directories under `crates/`: each one with a `Cargo.toml` (`crates/support` has none)."""
    return sorted(path.parent.name for path in (root / "crates").glob("*/Cargo.toml"))


def unfloored(crates, floors):
    """The crates with neither a floor nor a stated reason to have none, and the listed reasons that
    name no crate (a crate renamed or removed)."""
    exempt = floors.get(NO_LINES, {})
    missing = [crate for crate in crates if crate not in floors["crates"] and crate not in exempt]
    stale = sorted(crate for crate in {**exempt, **floors.get(DEVICE, {})} if crate not in crates)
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


def under_minimum(report, floors):
    """The crates under the minimum, less those whose uncovered code needs a device."""
    minimum, exempt = floors.get("minimum", MINIMUM), floors.get(DEVICE, {})
    return [crate for crate, block in report["crates"].items()
            if block["lines"]["percent"] < minimum and crate not in exempt]


def updated(report, floors):
    """Floors raised to the measurement (rounded down to a hundredth); never lowered, and never under
    MINIMUM but for a crate whose uncovered code needs a device."""
    out = {crate: floors["crates"][crate] for crate in unmeasured(report, floors)}
    for crate, block in report["crates"].items():
        measured = int(block["lines"]["percent"] * 100) / 100
        least = 0.0 if crate in floors.get(DEVICE, {}) else MINIMUM
        out[crate] = max(least, floors["crates"].get(crate, 0.0), measured)
    new = {"minimum": MINIMUM, "crates": dict(sorted(out.items()))}
    for reasons in (NO_LINES, DEVICE):
        if reasons in floors:
            new[reasons] = floors[reasons]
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
            print(f"coverage: `{NO_LINES}` or `{DEVICE}` names {crate}, which is not a crate under crates/")
        if missing or stale:
            sys.exit(1)
        return
    report = json.loads((root / REPORT).read_text())
    if arguments.update:
        new = updated(report, floors)
        under = under_minimum(report, floors)
        if under:
            sys.exit(f"coverage: below the {MINIMUM:g}% minimum, so no floor is raised to it: {', '.join(under)}")
        path.write_bytes((json.dumps(new, indent=1) + "\n").encode())
        print(f"coverage: floors written for {len(new['crates'])} crates")
        return
    below, missing = check(report, floors)
    minimum = under_minimum(report, floors)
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
