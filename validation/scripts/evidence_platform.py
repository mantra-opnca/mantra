"""The platform the committed evidence is recorded on (issue #294): `validation/evidence_platform.json`.

The engine's transcendental functions come from the platform's C runtime, so another platform
computes the same model differently in the last bits. A comparison of bits holds only on the
platform that recorded them; `crates/support/evidence_platform.rs` is the Rust half.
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
