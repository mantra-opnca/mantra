"""Where a study that runs in a smoke and a full tier writes its outputs (issue #273).

The rule: **a smoke run only ever writes smoke-marked files.** The full tier keeps the plain names
and owns `README.md`; the smoke tier, which `just validation` runs, writes

    reports/<stem>_smoke.json     beside  reports/<stem>.json
    assets/<stem>-smoke.<ext>     beside  assets/<stem>.<ext>
    README.smoke.md               beside  README.md

so the every-commit slice can never replace the on-demand full evidence, and the full evidence can
never be mistaken for the slice. `check_evidence_tiers.py` holds the tree to it.

Every script of a two-tier study takes `--mode` through `add_mode_argument` and names its outputs
through the functions here, never by hand.
"""

import re
from pathlib import Path

MODES = ("smoke", "full")
STAMP = "<!-- evidence-tier: {mode} -->"
STAMP_PATTERN = re.compile(r"<!-- evidence-tier: (smoke|full) -->")


def add_mode_argument(parser):
    """`--mode smoke|full`, required: the recipe states the tier, a script never assumes one."""
    parser.add_argument("--mode", required=True, choices=MODES)


def _check(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode == "smoke"


def report_path(reports_dir, stem, mode):
    return Path(reports_dir) / f"{stem}{'_smoke' if _check(mode) else ''}.json"


def asset_name(stem, ext, mode):
    """File name of a figure, for a link written into rendered text."""
    return f"{stem}{'-smoke' if _check(mode) else ''}.{ext}"


def asset_path(assets_dir, stem, ext, mode):
    return Path(assets_dir) / asset_name(stem, ext, mode)


def readme_path(layer_dir, mode):
    return Path(layer_dir) / ("README.smoke.md" if _check(mode) else "README.md")


def smoke_notice(full_recipe):
    return (
        "> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten "
        "by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by "
        f"`just {full_recipe}`; a smoke run never writes it.\n"
    )


def _stamped(text, mode):
    text = STAMP_PATTERN.sub("", text).rstrip("\n")
    return f"{text}\n\n{STAMP.format(mode=mode)}\n"


def write_readme(layer_dir, mode, text, full_recipe):
    """Write a wholly generated README for `mode`. `text` starts with its `# ` heading; a smoke
    page gets the notice directly under it."""
    if _check(mode):
        heading, _, body = text.partition("\n")
        text = f"{heading}\n\n{smoke_notice(full_recipe)}{body}"
    path = readme_path(layer_dir, mode)
    path.write_bytes(_stamped(text, mode).encode())
    return path


def rendered_readme(layer_dir, mode, blocks, title, full_recipe):
    """The page `splice_readme_blocks` would write for `mode`, and its path, without writing it:
    what a renderer's `--check` compares with the file. A check never touches the page, so two
    renderers that share one page (the jobs README) can be checked at the same time.
    """
    wrapped = {
        name: f"<!-- {name}:start -->\n{body.strip(chr(10))}\n<!-- {name}:end -->"
        for name, body in blocks.items()
    }
    path = readme_path(layer_dir, mode)
    if _check(mode):
        text = f"# {title}\n\n{smoke_notice(full_recipe)}\n" + "\n\n".join(wrapped.values()) + "\n"
    else:
        text = path.read_text()
        for name, block in wrapped.items():
            pattern = re.compile(
                rf"<!-- {re.escape(name)}:start -->.*<!-- {re.escape(name)}:end -->", re.S
            )
            if not pattern.search(text):
                raise SystemExit(f"{path}: missing the {name}:start/end markers")
            text = pattern.sub(lambda _m, block=block: block, text)
    return path, _stamped(text, mode)


def check_readme_blocks(layer_dir, mode, blocks, title, full_recipe, renderer):
    """Fail when the page differs from what `blocks` render, writing nothing."""
    path, text = rendered_readme(layer_dir, mode, blocks, title, full_recipe)
    if not path.exists() or path.read_text() != text:
        raise SystemExit(f"{path} is out of date; run python3 validation/scripts/{renderer}")


def splice_readme_blocks(layer_dir, mode, blocks, title, full_recipe):
    """Write generated blocks for `mode`. `blocks` maps a marker name to its text, and each lives
    between `<!-- NAME:start -->` and `<!-- NAME:end -->`.

    Full: replace each block inside the hand-written `README.md`. Smoke: write the same blocks,
    in order, as `README.smoke.md` under `title` and the smoke notice.
    """
    path, text = rendered_readme(layer_dir, mode, blocks, title, full_recipe)
    path.write_bytes(text.encode())
    return path
