"""Receiver impairments (D14) that make generated waveforms look like captured I/Q rather than ideal math.

Applied to every generated signal before AWGN, so the bundle's "clean" copy means "impaired, no AWGN".
Magnitudes are deliberately mild: they change the signal's texture without hiding its modulation.
"""
import numpy as np


def impair(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(L,) complex -> (L,) complex128: phase noise, multipath, IQ imbalance, DC offset (in that order)."""
    L = len(x)
    y = x * np.exp(1j * np.cumsum(rng.normal(0, rng.uniform(0, 0.01), L)))  # oscillator phase noise (random walk)
    taps = int(rng.integers(2, 4))                                            # 2-3 echoes, 1-10 samples late
    for d in rng.choice(np.arange(1, 11), size=taps - 1, replace=False):
        g = rng.uniform(0.1, 0.4) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        y = y + g * np.concatenate([np.zeros(d, complex), y[:-d]])
    eps, phi = rng.uniform(0, 0.1), np.deg2rad(rng.uniform(0, 5))             # IQ gain / phase imbalance
    y = y.real * (1 + eps) + 1j * (np.sin(phi) * y.real + np.cos(phi) * y.imag)
    return y + rng.uniform(0, 0.05) * np.exp(1j * rng.uniform(0, 2 * np.pi))  # DC offset
