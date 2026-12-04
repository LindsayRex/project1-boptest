"""Independent pure-Python/NumPy Golden Ruler oracles for BOPTEST KPI calculations.

Imports ZERO modules from BOPTEST so test assertions never suffer circular self-grading.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

SECONDS_PER_HOUR = 3600.0
JOULES_PER_KWH = 3_600_000.0


def exact_trapezoid(y: Sequence[float] | np.ndarray, t: Sequence[float] | np.ndarray) -> float:
    """Compute exact piecewise-linear trapezoidal integral sum 0.5*(y[i]+y[i+1])*(t[i+1]-t[i])."""
    ya = np.asarray(y, dtype=np.float64)
    ta = np.asarray(t, dtype=np.float64)
    if ya.shape != ta.shape:
        raise ValueError(f"Shape mismatch: y={ya.shape} vs t={ta.shape}")
    if ya.size < 2:
        return 0.0
    dt = np.diff(ta)
    if np.any(dt < 0.0):
        raise ValueError("Time vector must be non-decreasing")
    return float(np.sum(0.5 * (ya[:-1] + ya[1:]) * dt))


def thermal_discomfort_ref(
    t: Sequence[float] | np.ndarray,
    zone_temps_by_zone: Mapping[str, Sequence[float] | np.ndarray],
    lower_setp_by_zone: Mapping[str, Sequence[float] | np.ndarray],
    upper_setp_by_zone: Mapping[str, Sequence[float] | np.ndarray],
) -> tuple[float, dict[str, float]]:
    """Reference thermal discomfort [K·h/zone] normalized by number of thermal zones."""
    n_zones = len(zone_temps_by_zone)
    if n_zones == 0:
        return 0.0, {}
    per_bound: dict[str, float] = {}
    total = 0.0
    for zone_id, temp in zone_temps_by_zone.items():
        tz = np.asarray(temp, dtype=np.float64)
        lo = np.asarray(lower_setp_by_zone[zone_id], dtype=np.float64)
        hi = np.asarray(upper_setp_by_zone[zone_id], dtype=np.float64)
        d_lo = np.maximum(lo - tz, 0.0)
        d_hi = np.maximum(tz - hi, 0.0)
        lo_kh = exact_trapezoid(d_lo, t) / SECONDS_PER_HOUR
        hi_kh = exact_trapezoid(d_hi, t) / SECONDS_PER_HOUR
        per_bound[f"{zone_id}:lower"] = lo_kh
        per_bound[f"{zone_id}:upper"] = hi_kh
        total += (lo_kh + hi_kh) / n_zones
    return total, per_bound


def iaq_discomfort_ref(
    t: Sequence[float] | np.ndarray,
    co2_by_zone: Mapping[str, Sequence[float] | np.ndarray],
    upper_co2_by_zone: Mapping[str, Sequence[float] | np.ndarray],
) -> tuple[float, dict[str, float]]:
    """Reference IAQ CO2 discomfort [ppm·h/zone] normalized by number of zones."""
    n_zones = len(co2_by_zone)
    if n_zones == 0:
        return 0.0, {}
    per_zone: dict[str, float] = {}
    total = 0.0
    for zone_id, co2 in co2_by_zone.items():
        c = np.asarray(co2, dtype=np.float64)
        hi = np.asarray(upper_co2_by_zone[zone_id], dtype=np.float64)
        d_hi = np.maximum(c - hi, 0.0)
        val = exact_trapezoid(d_hi, t) / SECONDS_PER_HOUR
        per_zone[zone_id] = val
        total += val / n_zones
    return total, per_zone


def energy_kwh_per_m2_ref(
    t: Sequence[float] | np.ndarray,
    power_w_by_signal: Mapping[str, Sequence[float] | np.ndarray],
    area_m2: float,
) -> tuple[float, dict[str, float]]:
    """Reference total energy [kWh/m²] and per-signal energy [kWh] using exact 1/3.6e6."""
    if area_m2 <= 0.0:
        raise ValueError("area_m2 must be positive")
    per_signal: dict[str, float] = {}
    total = 0.0
    for sig, p_w in power_w_by_signal.items():
        kwh = exact_trapezoid(p_w, t) / JOULES_PER_KWH
        per_signal[sig] = kwh
        total += kwh / area_m2
    return total, per_signal


def weighted_energy_ref(
    t: Sequence[float] | np.ndarray,
    power_w_by_signal: Mapping[str, Sequence[float] | np.ndarray],
    factor_per_kwh_by_signal: Mapping[str, Sequence[float] | np.ndarray],
    area_m2: float,
) -> tuple[float, dict[str, float]]:
    """Reference cost [currency/m²] or emissions [kgCO₂/m²] via exact trapezoid integral."""
    if area_m2 <= 0.0:
        raise ValueError("area_m2 must be positive")
    per_signal: dict[str, float] = {}
    total = 0.0
    for sig, p_w in power_w_by_signal.items():
        pa = np.asarray(p_w, dtype=np.float64)
        fa = np.asarray(factor_per_kwh_by_signal[sig], dtype=np.float64)
        val = exact_trapezoid(pa * fa, t) / JOULES_PER_KWH
        per_signal[sig] = val
        total += val / area_m2
    return total, per_signal


def time_weighted_bin_mean_peak_kw_per_m2_ref(
    t: Sequence[float] | np.ndarray,
    power_w_by_signal: Mapping[str, Sequence[float] | np.ndarray],
    area_m2: float,
    bin_width_s: float = 900.0,
) -> tuple[float, dict[str, float]]:
    """Exact time-weighted bin-average peak demand [kW/m²] invariant to non-uniform CVODE grids.

    Each bin k covers [k*bin_width_s, (k+1)*bin_width_s). On any piecewise-linear trajectory
    P(t), the bin mean is (1 / covered_duration) * integral_{bin} P(t) dt, completely invariant
    to arbitrary insertion of redundant intermediate or duplicate CVODE timestamps.
    """
    if area_m2 <= 0.0 or bin_width_s <= 0.0:
        raise ValueError("area_m2 and bin_width_s must be positive")
    ta = np.asarray(t, dtype=np.float64)
    if ta.size == 0 or not power_w_by_signal:
        raise ValueError("Empty time or signal series")
    sigs = list(power_w_by_signal.keys())
    mat = np.vstack([np.asarray(power_w_by_signal[s], dtype=np.float64) for s in sigs])  # (S, N)
    if ta.size == 1 or float(ta[-1] - ta[0]) == 0.0:
        tot_w = float(np.sum(mat[:, -1]))
        peak_kw_m2 = tot_w / area_m2 / 1000.0
        return peak_kw_m2, {s: float(mat[i, -1]) / area_m2 / 1000.0 for i, s in enumerate(sigs)}

    bin_int: dict[int, np.ndarray] = {}
    bin_dur: dict[int, float] = {}
    for i in range(ta.size - 1):
        t0 = float(ta[i])
        t1 = float(ta[i + 1])
        dt = t1 - t0
        if dt <= 0.0:
            continue
        p0 = mat[:, i]
        p1 = mat[:, i + 1]
        k_start = math.floor(t0 / bin_width_s)
        k_end = math.floor(math.nextafter(t1, -math.inf) / bin_width_s)
        for k in range(k_start, k_end + 1):
            a = max(t0, k * bin_width_s)
            b = min(t1, (k + 1) * bin_width_s)
            seg_dt = b - a
            if seg_dt <= 0.0:
                continue
            f_a = (a - t0) / dt
            f_b = (b - t0) / dt
            pa = p0 + f_a * (p1 - p0)
            pb = p0 + f_b * (p1 - p0)
            contrib = 0.5 * (pa + pb) * seg_dt
            if k not in bin_int:
                bin_int[k] = np.zeros(len(sigs), dtype=np.float64)
                bin_dur[k] = 0.0
            bin_int[k] += contrib
            bin_dur[k] += seg_dt

    best_k = None
    best_tot = -math.inf
    best_vec = None
    # Only completely covered bins are 15-minute intervals; partly covered ones count only if none is complete.
    complete = [k for k in bin_int if bin_dur[k] >= bin_width_s * (1.0 - 1e-9)]
    for k in sorted(complete or bin_int):
        avg_w = bin_int[k] / bin_dur[k]
        tot_kw_m2 = float(np.sum(avg_w)) / area_m2 / 1000.0
        if tot_kw_m2 > best_tot:
            best_tot = tot_kw_m2
            best_k = k
            best_vec = avg_w / area_m2 / 1000.0
    assert best_k is not None and best_vec is not None
    return best_tot, {s: float(best_vec[i]) for i, s in enumerate(sigs)}


def actuator_total_variation_ref(
    t: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    a: float | None = None,
    b: float | None = None,
) -> float:
    """Exact total variation sum |y[i+1] - y[i]| over [a, b], safe on duplicate timestamps."""
    ta = np.asarray(t, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if ta.size == 0:
        return 0.0
    lo = float(ta[0]) if a is None else float(a)
    hi = float(ta[-1]) if b is None else float(b)
    mask = (ta >= lo) & (ta <= hi)
    ys = ya[mask]
    if ys.size < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(ys))))
