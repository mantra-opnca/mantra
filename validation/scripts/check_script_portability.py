#!/usr/bin/env python3
"""Issue #294: a validation script writes the same bytes on every platform.

Text mode translates "\\n" to the platform's line ending, so on Windows `Path.write_text` and a
text-mode `open(..., "w")` write CRLF into reports and fixtures the drift gate compares byte for
byte. A script writes `path.write_bytes(text.encode())`, or opens with `newline="\\n"` (or `""`
for the csv module, which ends its own rows). `Path.write_text(newline=...)` is not used: it is
Python 3.10 and later. Reads are UTF-8 through `PYTHONUTF8=1`, which the justfile exports.

    python3 validation/scripts/check_script_portability.py [ROOT]
"""

import ast
import sys
from pathlib import Path

SCANNED = ("validation", "adapters")
WRITE_MODES = ("w", "a", "x")


def text_write_mode(call):
    """The mode string of an `open(...)`/`.open(...)` call when it writes text, else None."""
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    if name != "open":
        return None
    is_method = isinstance(func, ast.Attribute)
    mode_node = None
    positional = call.args[0 if is_method else 1:]
    if positional:
        mode_node = positional[0]
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode_node = keyword.value
    if not (isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str)):
        return None
    mode = mode_node.value
    if "b" in mode or not any(flag in mode for flag in WRITE_MODES):
        return None
    return mode


def findings(path, source):
    out = []
    for node in ast.walk(ast.parse(source, str(path))):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "write_text":
            out.append((node.lineno, "`.write_text(...)` writes CRLF on Windows; use `.write_bytes(text.encode())`"))
            continue
        mode = text_write_mode(node)
        if mode and not any(keyword.arg == "newline" for keyword in node.keywords):
            out.append((node.lineno, f'text-mode open("{mode}") without `newline=`; pass newline="\\n" (or "" for csv)'))
    return out


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    problems = []
    scanned = 0
    for top in SCANNED:
        for path in sorted((root / top).rglob("*.py")):
            if any(part in (".venv", "__pycache__") for part in path.parts):
                continue
            scanned += 1
            relative = path.relative_to(root).as_posix()
            for line, message in findings(relative, path.read_bytes().decode("utf-8")):
                problems.append(f"{relative}:{line}: {message}")
    if problems:
        print("\n".join(problems))
        sys.exit(f"script portability: {len(problems)} platform-dependent write(s) in {scanned} scripts")
    print(f"script portability: {scanned} scripts write the same bytes on every platform")


if __name__ == "__main__":
    main()
