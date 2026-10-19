#!/usr/bin/env python3
"""Issue #263: the figure and README tables of `stopping_policy_evidence`.

Reads `validation/stopping_policy/reports/stopping_policy.json` (written by the `stopping_policy_evidence`
example), writes `stopping_policy.png` beside it and rewrites the tables of
`validation/stopping_policy/README.md` between the `<!-- tables:begin/end -->` markers.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root / "validation/scripts"))
report_dir = root / "validation/stopping_policy/reports"
report = json.loads((report_dir / "stopping_policy.json").read_text())


def md(text):
    """A cell with a pipe would end its column early."""
    return str(text).replace("|", "\\|")


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(group):
    lines = [f"**{md(group['title'])}**", "",
             "| Optimizer | Rule | Converged | Ended on | Iterations | Objective | Largest radius | Rejected steps |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for row in group["rows"]:
        lines.append("| " + " | ".join(md(c) for c in [
            row["optimizer"], row["rule"], fmt(row["converged"]), row["ended_on"], row["iterations"],
            fmt(row["objective"]), fmt(row["largest_radius"], 2), row["rejected_steps"]]) + " |")
    return "\n".join(lines)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style
    dashboard_style.use()

    groups = {g["name"]: g for g in report["groups"]}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    colors = dashboard_style.SERIES

    plateau = groups["plateau_objective"]["rows"]
    optimizers = list(dict.fromkeys(r["optimizer"] for r in plateau))
    forms = ["historical", "absolute", "relative"]
    width = 0.27
    for k, form in enumerate(forms):
        values = [next(r["iterations"] for r in plateau if r["optimizer"] == o and r["rule"] == form)
                  for o in optimizers]
        axes[0].bar([i + (k - 1) * width for i in range(len(optimizers))], values, width,
                    color=colors[k], label=form)
    axes[0].set_xticks(range(len(optimizers)))
    axes[0].set_xticklabels(optimizers, rotation=25, ha="right", fontsize=8)
    axes[0].set(title="Plateau objective form: iterations to stop", ylabel="iterations")
    axes[0].legend(fontsize=8)

    gate = groups["plateau_step_gate"]["rows"]
    axes[1].bar(range(len(gate)), [r["iterations"] for r in gate], color=colors[0])
    axes[1].set_xticks(range(len(gate)))
    axes[1].set_xticklabels([r["rule"] for r in gate], rotation=20, ha="right", fontsize=8)
    axes[1].set(title="Trust-region plateau step gate (rtr)", ylabel="iterations (60 = budget)")

    armijo = groups["armijo"]["rows"]
    rules = list(dict.fromkeys(r["rule"] for r in armijo))
    names = list(dict.fromkeys(r["optimizer"] for r in armijo))
    for k, rule in enumerate(rules):
        values = [next(r["iterations"] for r in armijo if r["optimizer"] == o and r["rule"] == rule)
                  for o in names]
        axes[2].bar([i + (k - 1.5) * 0.2 for i in range(len(names))], values, 0.2,
                    color=colors[k % len(colors)], label=rule)
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names, fontsize=8)
    axes[2].set(title="Armijo constants (initial step 100)", ylabel="iterations (60 = budget)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(True, axis="y")
    fig.suptitle("Declared stopping and step-acceptance rules: each changes the outcome it names")
    fig.tight_layout()
    fig.savefig(report_dir / "stopping_policy.png", dpi=140)


def update_readme():
    path = root / "validation/stopping_policy/README.md"
    text = path.read_text()
    begin, end = "<!-- tables:begin -->", "<!-- tables:end -->"
    head, rest = text.split(begin)
    tail = rest.split(end)[1]
    body = "\n\n".join(table(g) for g in report["groups"])
    path.write_bytes(f"{head}{begin}\n{body}\n{end}{tail}".encode())


plot()
update_readme()
