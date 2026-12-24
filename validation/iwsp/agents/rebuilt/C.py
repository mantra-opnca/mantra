import math


def f(WT):
    EFFECT = 1.0 + 0.4 * math.tanh((WT - 70.0) / 20.0)
    return [EFFECT]
