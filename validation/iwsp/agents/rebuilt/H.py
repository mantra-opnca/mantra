import math


def f(CENTRAL, RENAL):
    """CENTRAL in mg, RENAL in mL/min."""
    saturation = math.tanh(CENTRAL / 60.0)
    renal_fraction = 0.5 + 0.5 * math.tanh((RENAL - 60.0) / 22.0)
    return [saturation, renal_fraction]
