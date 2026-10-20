#!/usr/bin/env python3
"""Render validation/profiling/README.md's exact fourth-order storage tables from
`reports/higher_order_dual_scaling.json` (`just higher-order-dual-scaling`, `just validation`;
issue #174). Timings are the report's, marked informational there. `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_profiling.py [ROOT] [--check]
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import table  # noqa: E402

COMMAND = "python3 validation/scripts/render_profiling.py"
MIB = 1024 * 1024


def size(bytes_):
    mib = bytes_ / MIB
    return f"{mib / 1024:.2f} GiB" if mib >= 1024 else f"{mib:.2f} MiB"


def storage_block(report):
    return table(
        ["`n`", "Dense d0-d4 bytes", "Packed bytes", "Reduction", "Owned composite time",
         "Owned multiply/composite allocations"],
        ["---:"] * 6,
        [[f"{row['dimension']}", f"{row['dense_bytes']:,}", f"{row['packed_bytes']:,}",
          f"{row['storage_reduction_ratio']:.2f}x", f"{row['owned_composite_elapsed_ms']:.3f} ms",
          f"{row['owned_multiply_allocations']} / {row['owned_composite_allocations']}"]
         for row in report["measured"]],
    )


def projected_block(report):
    return table(
        ["`n`", "Packed entries", "Packed bytes", "Approximate binary size"],
        ["---:"] * 4,
        [[f"{row['dimension']:,}", f"{row['packed_entries']:,}", f"{row['packed_bytes']:,}",
          size(row["packed_bytes"])] for row in report["projected"]],
    )


def budget_block(report):
    return (f"The report's {report['reference_single_dual_budget_bytes'] // MIB} MiB marker is "
            "only a representative per-carrier numeric-payload budget used by the automated "
            "check; it is not a MANTRA limit.")


def replace(text, name, body):
    begin, end = f"<!-- generated:{name}:begin -->", f"<!-- generated:{name}:end -->"
    pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.S)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"validation/profiling/README.md: expected one {name} generated block")
    return pattern.sub(lambda _m: f"{begin}\n{body}\n{end}", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "profiling"
    report = json.loads((layer / "reports" / "higher_order_dual_scaling.json").read_text())
    path = layer / "README.md"
    before = path.read_text()
    text = before
    for name, body in (("storage", storage_block(report)), ("projected", projected_block(report)),
                       ("budget", budget_block(report))):
        text = replace(text, name, body)
    if args.check:
        if text != before:
            raise SystemExit(f"{path} is out of date with its reports; run {COMMAND}")
        return
    path.write_bytes(text.encode())


if __name__ == "__main__":
    main()
