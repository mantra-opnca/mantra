#!/usr/bin/env python3
"""Issue #34: flatten every composition fixture with `mantra compose`.

Writes `validation/model_composition/flattened/<name>.model.json` and `<name>.record.json` for each
`validation/model_composition/fixtures/<name>.composition.json`. With `--check` it writes nothing
and fails unless each committed flattened package is exactly what the composition flattens to now,
so a change to the flattener that changes a composite is never silent.

Usage: model_composition_compose.py ROOT [--check]
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".").resolve()
CHECK = "--check" in sys.argv[1:]
FIXTURES = ROOT / "validation/model_composition/fixtures"
FLATTENED = ROOT / "validation/model_composition/flattened"
MANTRA = ROOT / "target/release/mantra"


def main():
    FLATTENED.mkdir(parents=True, exist_ok=True)
    failures = []
    for composition in sorted(FIXTURES.glob("*.composition.json")):
        name = composition.name.removesuffix(".composition.json")
        document = json.loads(composition.read_text())
        args = [str(MANTRA), "compose", str(composition),
                "--output", str(FLATTENED / f"{name}.model.json")]
        for child in document["children"]:
            args += ["--child", f"{child['namespace']}={ROOT / child['source']}"]
        if CHECK:
            args.append("--check")
        else:
            args += ["--record", str(FLATTENED / f"{name}.record.json")]
        result = subprocess.run(args, capture_output=True, text=True, cwd=ROOT)
        if result.returncode:
            failures.append(f"{name}: {result.stderr.strip()}")
        elif not CHECK:
            print(f"flattened {name}")
    if failures:
        raise SystemExit("mantra compose:\n- " + "\n- ".join(failures))
    if CHECK:
        print("every committed flattened composition is what its composition flattens to")


if __name__ == "__main__":
    main()
