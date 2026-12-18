"""Kinetic clock on the frozen M2.1 phase geometry."""

import numpy as np
from scipy.integrate import cumulative_simpson, cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from chemar_global_reaction import E_SCALE, N_SCALE, R, T_STAR


GRID_SIZE = 2001
Z_MAX = 28.


def rate_features(t):
    t = np.asarray(t)
    return np.stack((np.ones_like(t), N_SCALE * np.log(t / T_STAR), -E_SCALE * (1. / t - 1. / T_STAR)), axis=-1)


class KineticClock:
    def __init__(self, phase, grid_size=GRID_SIZE):
        self.phase = phase
        self.cstar = min(phase.base.c0[0] / 2, phase.base.c0[1])
        if self.cstar <= 0 or len(phase.q_nodes) != 3 or phase.q_nodes[1] != .46:
            raise ValueError('Kinetics require the frozen one-knot M2.1 phase at q=0.46 and both reactants')
        self.knot_z = -np.log1p(-phase.q_nodes[1])
        self.grid_size = grid_size
        unit = np.linspace(0., 1., grid_size)
        lower = self.knot_z * unit**1.55
        upper = self.knot_z + (Z_MAX - self.knot_z) * unit**1.65
        self.z = np.r_[lower, upper[1:]]
        self.q = -np.expm1(-self.z)
        self.temperature, _, c = phase.at_q(self.q)
        self.features = rate_features(self.temperature)
        if np.any(c[:, :2] <= 0):
            raise ValueError('The cancelled clock requires positive H2 and O2 along the frozen phase path')
        self.inverse_prefactor = self.cstar / np.prod(c[:, :2], axis=1)
        self.interpolators = [PchipInterpolator(self.z[part], self.temperature[part])
                              for part in (slice(None, grid_size), slice(grid_size - 1, None))]

    def clock(self, parameters):
        integrand = self.inverse_prefactor * np.exp(-(self.features @ parameters))
        index = self.grid_size - 1
        parts = []
        for indices in (slice(None, index + 1), slice(index, None)):
            part = cumulative_simpson(integrand[indices], x=self.z[indices], initial=0.)
            if np.any(np.diff(part) < 0.):
                part = cumulative_trapezoid(integrand[indices], x=self.z[indices], initial=0.)
            parts.append(part)
        return np.r_[parts[0], parts[0][-1] + parts[1][1:]]

    def extent_at_temperature(self, temperature):
        phase = self.phase
        temperature = np.asarray(temperature, dtype=float)
        if np.any((temperature < phase.base.t0 - 1e-9) | (temperature > phase.base.end_temperature + 1e-9)):
            raise ValueError('A temperature is outside the reachable frozen phase interval')
        u = phase.base.thermo.energies(temperature)
        index = np.searchsorted(phase.temperature_nodes[1:-1], temperature, side='right')
        left, right = phase.nodes[index], phase.nodes[index + 1]
        f = (phase.base.energy - np.sum(u * left, axis=-1)) / np.sum(u * (right - left), axis=-1)
        if np.any((f < -1e-9) | (f > 1 + 1e-9)):
            raise ValueError('Temperature inversion is outside its phase segment')
        a, b = phase.q_nodes[index], phase.q_nodes[index + 1]
        return a + np.clip(f, 0, 1) * (b - a)

    def positions(self, temperature):
        q = self.extent_at_temperature(temperature)
        if np.any(q >= 1):
            raise ValueError('An observation landmark lies at the asymptotic equilibrium temperature')
        return -np.log1p(-q)

    def temperature_at_z(self, z):
        z = np.asarray(z)
        t = np.empty_like(z)
        lower = z <= self.knot_z
        t[lower] = self.interpolators[0](z[lower])
        t[~lower] = self.interpolators[1](z[~lower])
        return t

    def concentrations_at_q(self, q):
        phase = self.phase
        index = np.searchsorted(phase.q_nodes[1:-1], q, side='right')
        f = (q - phase.q_nodes[index]) / (phase.q_nodes[index + 1] - phase.q_nodes[index])
        return (1 - f[..., None]) * phase.nodes[index] + f[..., None] * phase.nodes[index + 1]

    def profile(self, clock, times):
        times = np.asarray(times)
        z = np.interp(times, clock, self.z)
        end = times > clock[-1]
        temperature = np.where(end, self.phase.base.end_temperature, self.temperature_at_z(z))
        q = np.where(end, 1., -np.expm1(-z))
        return temperature, self.concentrations_at_q(q)

    def diagnostic(self, time, temperature):
        base = self.phase.base
        reachable = (temperature >= base.t0) & (temperature < base.end_temperature)
        rising = np.r_[True, temperature[1:] > np.maximum.accumulate(temperature[:-1])]
        keep = np.flatnonzero(reachable & rising)
        q = self.extent_at_temperature(temperature[keep])
        rows = []
        for branch in (q < .46, q >= .46):
            index = keep[branch]
            values, distinct = np.unique(q[branch], return_index=True)
            index = index[distinct]
            ts = time[index]
            if len(values) < 5 or np.any(np.diff(ts) <= 0):
                continue
            mids = values[2:-2]
            dt1 = ts[3:-1] - ts[1:-3]
            dt2 = ts[4:] - ts[:-4]
            slope = PchipInterpolator(values, ts).derivative()(mids)
            secant_1 = dt1 / (values[3:-1] - values[1:-3])
            secant_2 = dt2 / (values[4:] - values[:-4])
            c = self.concentrations_at_q(mids)
            denom = np.prod(c[:, :2], axis=1) * (1 - mids)
            relative = np.maximum(abs(slope / secant_1 - 1), abs(slope / secant_2 - 1))
            reliable = ((mids >= .025) & (mids <= .94) & (slope > 0) & (dt1 >= 1e-12)
                        & (relative <= .20) & (denom >= 1e-4 * np.prod(base.c0[:2])))
            for i, accepted in enumerate(reliable):
                rows.append(dict(q=float(mids[i]), time_s=float(ts[i + 2]), T_K=float(temperature[index[i + 2]]),
                                 derivative_disagreement=float(relative[i]), accepted=bool(accepted),
                                 ln_k_eff=float(np.log(self.cstar / (denom[i] * slope[i]))) if accepted else None))
        return rows
