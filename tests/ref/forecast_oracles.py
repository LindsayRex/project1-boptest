"""Independent Golden Ruler oracles for forecast error emulation, filtering, and sliding windows.

Imports ZERO modules from BOPTEST.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def mean_filter_ref(data: Sequence[float] | np.ndarray, window_size: int = 3) -> np.ndarray:
    """Centered moving average over odd `window_size`, preserving exact zero samples and edges."""
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    arr = [float(x) for x in data]
    n = len(arr)
    half = window_size // 2
    out = list(arr)
    for i in range(half, n - half):
        if arr[i] == 0.0:
            continue
        out[i] = sum(arr[i - half : i + half + 1]) / float(window_size)
    return np.asarray(out, dtype=np.float64)


def ar1_temperature_ref(
    hp: int,
    f0: float,
    k0: float,
    f_coef: float,
    k_std: float,
    mu: float,
    seed: int,
) -> np.ndarray:
    """Exact Gaussian AR(1) recurrence oracle using an isolated NumPy Generator."""
    rng = np.random.default_rng(seed)
    out = np.zeros(hp, dtype=np.float64)
    out[0] = rng.normal(f0, k0)
    for i in range(hp - 1):
        out[i + 1] = rng.normal(out[i] * f_coef + mu, k_std)
    return out


def ar1_solar_ref(
    hp: int,
    ag0: float,
    bg0: float,
    phi: float,
    ag: float,
    bg: float,
    seed: int,
) -> np.ndarray:
    """Exact Laplace AR(1) recurrence oracle using an isolated NumPy Generator."""
    rng = np.random.default_rng(seed)
    out = np.zeros(hp, dtype=np.float64)
    out[0] = rng.laplace(ag0, bg0)
    for i in range(1, hp):
        out[i] = rng.laplace(out[i - 1] * phi + ag, bg)
    return out


def moving_average_window_ref(samples: Sequence[float], window: int) -> list[float]:
    """Exact causal sliding-window arithmetic mean retaining up to `window` latest samples."""
    if window < 1:
        raise ValueError("window must be >= 1")
    buf: list[float] = []
    means: list[float] = []
    for x in samples:
        buf.append(float(x))
        if len(buf) > window:
            buf.pop(0)
        means.append(sum(buf) / float(len(buf)))
    return means
