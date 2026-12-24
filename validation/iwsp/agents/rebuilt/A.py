import math


def f(C):
    """C in mg/L; returns [R1, R2], dimensionless."""
    a = math.tanh(C / 8.0)
    b = math.tanh(C / 40.0)
    return [a + b, a + 2.0 * b]
