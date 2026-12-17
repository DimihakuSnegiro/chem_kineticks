"""Reconstruct admissible M2.1 states from a sampled scalar temperature clock."""

import numpy as np


def resample_phase_temperature(phase, time_nodes, temperature_nodes, times):
    """Interpolate the clock, then use the original energy-consistent phase path."""
    time_nodes = np.asarray(time_nodes, dtype=float)
    temperature_nodes = np.asarray(temperature_nodes, dtype=float)
    times = np.asarray(times, dtype=float)
    if (time_nodes.ndim != 1 or temperature_nodes.shape != time_nodes.shape or len(time_nodes) < 2
            or not np.isfinite(time_nodes).all() or not np.isfinite(temperature_nodes).all()
            or np.any(np.diff(time_nodes) <= 0.) or np.any(np.diff(temperature_nodes) < 0.)):
        raise ValueError('The sampled M2.1 clock requires increasing time and nondecreasing temperature')
    if not np.isfinite(times).all() or np.any((times < time_nodes[0]) | (times > time_nodes[-1])):
        raise ValueError('Cannot evaluate a sampled M2.1 clock outside its recorded time range')
    temperature = np.interp(times, time_nodes, temperature_nodes)
    p, c = phase.at_temperature(temperature)
    return np.column_stack((temperature, p, c))


def adaptive_temperature_clock(clock, horizon=1e-3):
    """Sample at temperature marks so the induction and front occupy their own intervals."""
    if not np.isfinite(horizon) or horizon <= 0.:
        raise ValueError('The clock horizon must be positive')
    phase = clock.phase
    t0 = phase.base.t0
    rise = phase.base.end_temperature - t0
    thermal_knot = (phase.temperature_nodes[1:-1] - t0) / rise
    progress = np.unique(np.r_[np.geomspace(1e-8, .03, 48), np.linspace(.03, .995, 513), thermal_knot,
                               .997, .999, .9999, .99999, .999999, .9999999])
    temperature = t0 + rise * progress
    time = np.asarray(clock.landmarks(temperature), dtype=float)
    keep = (time > 0.) & (time < horizon)
    return np.r_[0., time[keep], horizon], np.r_[t0, temperature[keep], clock.profile(np.array([horizon]))[0, 0]]
