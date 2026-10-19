"""The population optimizer catalog, read from the built CLI (issue #231).

`mantra optimizers` prints what `mantra-fit` states once about every optimizer: its public name,
the other spellings it accepts, its family and status, a display name and its capabilities.
Validation scripts take their optimizer lists and legend labels from here instead of keeping
their own, and verifiers use `require_accounted_for` so that an optimizer missing from a report is
a failure unless the study excludes it by name with a reason.
"""

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def catalog():
    """The catalog as a list of dicts, in the order `mantra` lists the optimizers."""
    binary = REPOSITORY / "target/release/mantra"
    if os.name == "nt":
        binary = binary.with_suffix(".exe")
    if not binary.exists():
        raise SystemExit(f"{binary} is missing; build it with `cargo build --release -p mantra-cli`")
    result = subprocess.run([str(binary), "optimizers"], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"`mantra optimizers` failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def names():
    """Canonical optimizer names, catalog order."""
    return [spec["name"] for spec in catalog()]


def default_first():
    """Canonical names with the default optimizer first, the rest in catalog order."""
    specs = catalog()
    return [s["name"] for s in specs if s["status"] == "default"] + [s["name"] for s in specs if s["status"] != "default"]


def display_names():
    return {spec["name"]: spec["display_name"] for spec in catalog()}


def require_accounted_for(reported, excluded=None, what="report"):
    """Fails unless every catalog optimizer is in `reported` or excluded with a reason.

    `reported` holds arm names; an arm may be an optimizer under a named policy
    (`rtr-matrix-free`, `rtr@adaptive+predictor`), which counts for its optimizer.
    """
    excluded = excluded or {}
    reported = set(reported)

    def covered(name):
        return any(arm == name or arm.startswith((name + "-", name + "@")) for arm in reported)

    missing = [name for name in names() if not covered(name) and not excluded.get(name, "").strip()]
    if missing:
        raise SystemExit(
            f"{what} neither covers nor explicitly excludes: {', '.join(missing)} "
            f"(covered arms: {', '.join(sorted(reported))})"
        )
