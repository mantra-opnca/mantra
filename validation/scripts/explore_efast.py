"""Extended Fourier amplitude sensitivity test (eFAST), a validation-only comparator (issue #65, item 16).

A small independent numpy implementation of Saltelli, Tarantola and Chan (1999), not a production design:
it needs a complete, equally spaced periodic search curve per factor, so a failed evaluation cannot be kept
as a typed row with its own failure-indicator indices (the Saltelli path in `mantra explore` does that).
Used only on complete, failure-free closed-form functions by `explore_sensitivity.py`.
"""
import numpy as np

M_HARMONICS = 4


def frequencies(d, n_samples):
    """Frequency of the factor of interest (omega_max) and the d - 1 complementary frequencies."""
    w0 = (n_samples - 1) // (2 * M_HARMONICS)
    half = w0 // (2 * M_HARMONICS)  # complementary frequencies stay below omega_max / (2 M): no harmonic interference
    if d == 1:
        comp = np.array([], dtype=int)
    elif half >= d - 1:
        comp = np.floor(np.linspace(1, half, d - 1)).astype(int)
    else:
        comp = (np.arange(d - 1) % half) + 1
    return w0, comp


def minimum_samples(d):
    """Smallest odd per-curve sample size whose complementary frequencies are distinct (omega_max / 2M >= d - 1)."""
    w0 = 2 * M_HARMONICS * (d - 1)
    return 2 * M_HARMONICS * w0 + 1


def efast(f, d, lo, hi, n_samples, n_resamples, rng):
    """First-order and total indices of `f` on the box [lo, hi]^d. Uses d * n_resamples * n_samples evaluations."""
    n_samples |= 1  # odd, so the curve has a defined fundamental
    w0, comp = frequencies(d, n_samples)
    s = np.pi * (2 * np.arange(n_samples) - n_samples + 1) / n_samples  # one full period, endpoint not repeated
    first, total = np.zeros(d), np.zeros(d)
    for i in range(d):
        omega = np.empty(d, dtype=int)
        omega[i] = w0
        omega[np.arange(d) != i] = comp
        for _ in range(n_resamples):
            phi = rng.uniform(0, 2 * np.pi, d)
            u = 0.5 + np.arcsin(np.sin(omega[None, :] * s[:, None] + phi[None, :])) / np.pi
            y = f(lo + (hi - lo) * u)
            power = (np.abs(np.fft.fft(y - y.mean())) / n_samples) ** 2
            v = 2 * power[1:(n_samples - 1) // 2 + 1].sum()
            d1 = 2 * sum(power[p * w0] for p in range(1, M_HARMONICS + 1))
            d_comp = 2 * power[1:w0 // 2 + 1].sum()
            first[i] += d1 / v / n_resamples
            total[i] += (1 - d_comp / v) / n_resamples
    return first, total
