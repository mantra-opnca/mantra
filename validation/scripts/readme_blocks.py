"""Generated blocks in a hand-written validation README (issue #174).

A README's prose is written by hand; any number it states that a report holds lives between
`<!-- NAME:start -->` and `<!-- NAME:end -->` and is rendered from the report. `render(path, blocks,
check)` writes the blocks, or with `check` writes nothing and fails when the page is not what the
reports render to. `just validation` renders (so the gate sees what moved) and `just check` checks,
so a committed page always states its committed reports.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import table  # noqa: E402,F401  (re-exported for renderers)


def render(path, blocks, check, command, template=None):
    """`template`, when given, is the page's prose to fill in place of the page as it stands (a smoke
    page derived from its full page)."""
    path = Path(path)
    before = path.read_text() if path.exists() else ""
    text = before if template is None else template
    for name, body in blocks.items():
        pattern = re.compile(rf"<!-- {re.escape(name)}:start -->.*?<!-- {re.escape(name)}:end -->", re.S)
        if len(pattern.findall(text)) != 1:
            raise SystemExit(f"{path}: expected one {name}:start/end block")
        block = f"<!-- {name}:start -->\n{body.strip(chr(10))}\n<!-- {name}:end -->"
        text = pattern.sub(lambda _match, block=block: block, text)
    if check:
        if text != before:
            raise SystemExit(f"{path} is out of date with its reports; run {command}")
        return
    path.write_bytes(text.encode())
