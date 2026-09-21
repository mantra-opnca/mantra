"""The validation dark-dashboard style shared by the plot scripts.

The palette matches the older per-script constants (`BG_DARK`, `BG_CARD`, teal/orange/purple/blue/
pink accents); `use()` sets matplotlib's rcParams from it so a script only chooses series colours.
"""
import matplotlib.pyplot as plt

BG_DARK = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
BLUE = "#38bdf8"
PINK = "#f472b6"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

SERIES = [TEAL, ORANGE, PURPLE, BLUE, PINK]


def use():
    """Apply the dashboard style to every figure created afterwards."""
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "savefig.facecolor": BG_DARK,
            "axes.facecolor": BG_CARD,
            "axes.edgecolor": BORDER_CARD,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT_LIGHT,
            "axes.prop_cycle": plt.cycler(color=SERIES),
            "text.color": TEXT_LIGHT,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.5,
            "legend.facecolor": BG_CARD,
            "legend.edgecolor": BORDER_CARD,
        }
    )
