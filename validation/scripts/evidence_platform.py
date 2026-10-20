"""The platform the committed evidence is recorded on (issue #294): `validation/evidence_platform.json`.

Issue #296 computes every transcendental through the pure-Rust libm, so the Rust goldens compare
bit for bit on every platform and no test skips by platform any more. The validation gate still
treats numeric drift off this platform as drift (`compare_validation_reports.py`) until the full
evidence has been regenerated on another platform: the SIMD kernels the linear algebra picks by CPU
are the remaining platform dependence it has not been checked against.
"""

import json
import platform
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
