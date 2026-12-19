"""FeRx case inputs as the FeRx comparisons run them: one construction, shared by every script that
times FeRx against MANTRA (issue #437)."""
import re


def dense_omega(text):
    """MANTRA always estimates a full Omega, so the FeRx arm must too: the declared `omega NAME ~ v` lines become one
    `block_omega` over the same etas, same starting diagonal, zero starting off-diagonals."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if re.match(r"\s*omega\s+\w+\s*~\s*[\d.eE+-]+", l)]
    if not idx:
        return text
    names = [re.match(r"\s*omega\s+(\w+)", lines[i]).group(1) for i in idx]
    vals = [float(re.search(r"~\s*([\d.eE+-]+)", lines[i]).group(1)) for i in idx]
    rows = [", ".join(["0.0"] * j + [repr(vals[j])]) for j in range(len(vals))]
    block = f"  block_omega ({', '.join(names)}) = [\n" + ",\n".join("    " + r for r in rows) + "\n  ]"
    out = [l for k, l in enumerate(lines) if k not in idx[1:]]
    out[idx[0]] = block
    return "\n".join(out) + "\n"
