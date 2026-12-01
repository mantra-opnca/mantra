"""The platform the committed evidence is recorded on (issue #294): `validation/evidence_platform.json`.

Issue #296 computes every transcendental through the pure-Rust libm, so the Rust goldens compare
bit for bit on every platform and no test skips by platform any more. The validation gate still
treats numeric drift off this platform as drift (`compare_validation_reports.py`) until the full
evidence has been regenerated on another platform: the SIMD kernels the linear algebra picks by CPU
are the remaining platform dependence it has not been checked against.
"""

import json
import math
import platform
import re
from pathlib import Path

DECLARATION = Path("validation/evidence_platform.json")
# Python's names for the platform, in Rust's `std::env::consts` spelling.
OS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}
ARCH = {"arm64": "aarch64", "aarch64": "aarch64", "AMD64": "x86_64", "x86_64": "x86_64"}


def recorded(root):
    """`os-arch` of the evidence platform."""
    declared = json.loads((Path(root) / DECLARATION).read_text())
    return f"{declared['os']}-{declared['arch']}"


def current():
    system, machine = platform.system(), platform.machine()
    return f"{OS.get(system, system.lower())}-{ARCH.get(machine, machine.lower())}"


def on_evidence_platform(root):
    return current() == recorded(root)


# A number inside a sentence or a table row.
NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# How far a number a script computes may move off the evidence platform (its math library's last bits,
# which a finite difference or a rounding-floor error magnifies): relative, and absolute near zero.
DRIFT_RTOL, DRIFT_ATOL = 1e-6, 1e-7


def _close(old, new):
    return math.isclose(old, new, rel_tol=DRIFT_RTOL, abs_tol=DRIFT_ATOL)


def _agree(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(_agree(old[k], new[k]) for k in old)
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(map(_agree, old, new))
    if isinstance(old, bool) or isinstance(new, bool):
        return type(old) is type(new) and old == new
    if isinstance(old, float) or isinstance(new, float):
        return isinstance(old, (int, float)) and isinstance(new, (int, float)) and _close(old, new)
    if isinstance(old, str) and isinstance(new, str):
        return NUMBER.sub("#", old) == NUMBER.sub("#", new) and all(
            _close(float(a), float(b)) for a, b in zip(NUMBER.findall(old), NUMBER.findall(new)))
    return old == new


def agrees(root, committed, computed):
    """Whether a renderer's `--check` accepts what it computed against what is committed (a parsed
    report, or a page's text): equal on the evidence platform; off it, the same shape and words with
    every number within `DRIFT_RTOL` or `DRIFT_ATOL`."""
    if committed == computed:
        return True
    return not on_evidence_platform(root) and _agree(committed, computed)

