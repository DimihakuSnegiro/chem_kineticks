"""Separate induction and heat-release clocks on the frozen M2.1 geometry."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import lsq_linear

from chemar_arrhenius_study import LOWER, UPPER
from chemar_global_reaction import R
from chemar_m2 import SPECIES
from chemar_m2_study import chemistry
from chemar_m21_kinetics import KineticClock, rate_features


ANCHOR = .03
TAIL = .995
HEAT_GRID = 1201
HEAT_LANDMARKS = np.r_[np.linspace(.035, .97, 65), .98, .99, .995]
SPLINE_BREAKS = np.array([ANCHOR, .055, .10, .19, .32, .50, .70, .85, .94, TAIL])


def induction_basis(x, kind):
    x = np.atleast_2d(x)
    t, r, p = x.T
    columns = [np.ones_like(t), t, r, p]
    if kind in ('temperature2', 'temperature3', 'cross', 'quadratic', 'quadratic_cubic_T'):
        columns.append(t**2)
    if kind in ('temperature3', 'quadratic_cubic_T'):
        columns.append(t**3)
    if kind in ('cross', 'quadratic', 'quadratic_cubic_T'):
        columns.extend([t * r, t * p])
    if kind in ('quadratic', 'quadratic_cubic_T'):
        columns.extend([r**2, p**2, r * p])
    return np.column_stack(columns)


def ridge(x, y, penalty):
    weight = np.broadcast_to(penalty, x.shape[-1]).copy()
    weight[0] = 0.
    return np.linalg.solve(x.T @ x + np.diag(weight), x.T @ y)


def fit_induction(x, start, kind, alpha):
    design = induction_basis(x, kind)
    return dict(kind=kind, alpha=alpha, beta=ridge(design, np.log(start), alpha).tolist())


def induction_time(fit, x):
    return np.exp(induction_basis(x, fit['kind']) @ np.asarray(fit['beta']))


def heat_basis(s, x, family, interactions):
    s = np.clip(np.asarray(s), ANCHOR, TAIL)
    x = np.asarray(x)
    if family.startswith('poly'):
        degree = int(family[4:])
        v = 2 * (np.log(s / ANCHOR) / np.log(TAIL / ANCHOR)) - 1
        shape = np.polynomial.chebyshev.chebvander(v, degree)
    elif family == 'spline':
        degree = 3
        knots = np.r_[np.repeat(ANCHOR, degree), SPLINE_BREAKS, np.repeat(TAIL, degree)]
        shape = BSpline.design_matrix(s, knots, degree).toarray()[:, 1:]
        shape = np.column_stack((np.ones(len(s)), shape))
    else:
        raise ValueError(f'Unknown thermal rate basis {family}')
    x_by_s = np.broadcast_to(x, (len(s), 3))
    blocks = [shape, x_by_s]
    if interactions:
        blocks.append(x_by_s * (2 * s[:, None] - 1))
    return np.column_stack(blocks)


@dataclass
class HeatObservations:
    s: np.ndarray
    seconds: np.ndarray
    old_features: np.ndarray
    old_log_rate: np.ndarray
    thermal_log_rate: np.ndarray


def heat_observations(phase, fractions, time):
    base = phase.base
    middle = (fractions[:-1] + fractions[1:]) / 2
    dt = np.diff(time)
    if np.any(dt <= 0):
        raise ValueError('The heat-release observations must have strictly increasing time')
    s_z = -np.log1p(-fractions)
    temperature = base.t0 + (base.end_temperature - base.t0) * fractions
    # Invert q(T) algebraically on the two frozen segments without a clock grid.
    node = np.searchsorted(phase.temperature_nodes[1:-1], temperature, side='right')
    u = base.thermo.energies(temperature)
    c0, c1 = phase.nodes[node], phase.nodes[node + 1]
    w = (base.energy - np.sum(c0 * u, axis=1)) / np.sum((c1 - c0) * u, axis=1)
    q = phase.q_nodes[node] + w * np.diff(phase.q_nodes)[node]
    if np.any((q <= 0.) | (q >= 1.)) or np.any(np.diff(q) <= 0):
        raise ValueError('The inverted heat-release progress must lie between zero and one')
    q_z = -np.log1p(-q)
    t_mid = (temperature[:-1] + temperature[1:]) / 2
    _, c = phase.at_temperature(t_mid)
    cstar = min(base.c0[0] / 2, base.c0[1])
    return HeatObservations(middle, time - time[0], rate_features(t_mid),
                            np.log(np.diff(q_z) / dt) - np.log(c[:, 0] * c[:, 1] / cstar),
                            np.log(np.diff(s_z) / dt))


def fit_heat(observations, x, family, interactions=False, alpha=0.):
    if family == 'arrhenius':
        design = np.vstack([o.old_features for o in observations])
        target = np.concatenate([o.old_log_rate for o in observations])
        return dict(family=family, beta=lsq_linear(design, target, bounds=(LOWER, UPPER)).x.tolist())
    matrix = np.vstack([heat_basis(o.s, state, family, interactions) for o, state in zip(observations, x)])
    target = np.concatenate([o.thermal_log_rate for o in observations])
    penalty = (len(target) * alpha) * np.ones(matrix.shape[-1])
    penalty[-3:] *= 2.
    return dict(family=family, interactions=interactions, alpha=alpha, beta=ridge(matrix, target, penalty).tolist())


class ThermalRelease:
    def __init__(self, fit, x, grid_size=HEAT_GRID):
        z_start, self.tail_z = -np.log1p(-np.array([ANCHOR, TAIL]))
        self.z = np.linspace(z_start, self.tail_z, grid_size)
        s = -np.expm1(-self.z)
        self.rate = np.exp(heat_basis(s, x, fit['family'], fit['interactions']) @ fit['beta'])
        self.elapsed = cumulative_simpson(1. / self.rate, x=self.z, initial=0.)
        if np.any(np.diff(self.elapsed) <= 0) or not np.isfinite(self.elapsed).all():
            raise ValueError('Heat-release time must increase strictly')
        self.forward = PchipInterpolator(self.z, self.elapsed)
        self.inverse = PchipInterpolator(self.elapsed, self.z)

    def elapsed_at_s(self, s):
        s = np.asarray(s, dtype=float)
        if np.any((s < ANCHOR - 1e-13) | (s >= 1.)):
            raise ValueError('Elapsed heating time is defined between the anchor and equilibrium')
        z = -np.log1p(-np.maximum(s, ANCHOR))
        return self.forward(np.minimum(z, self.tail_z)) + np.maximum(z - self.tail_z, 0.) / self.rate[-1]

    def progress(self, elapsed):
        elapsed = np.asarray(elapsed)
        z = self.inverse(np.minimum(elapsed, self.elapsed[-1])) + np.maximum(elapsed - self.elapsed[-1], 0.) * self.rate[-1]
        return -np.expm1(-z)


class ArrheniusRelease:
    def __init__(self, fit, clock, parameters=None):
        self.kinetic = clock
        self.phase = clock.phase
        self.full_clock = clock.clock(np.asarray(fit['beta']) if parameters is None else parameters)
        base = self.phase.base
        self.anchor = float(self.full_at_s(np.array([ANCHOR]))[0])

    def full_at_s(self, s):
        base = self.phase.base
        temperature = base.t0 + s * (base.end_temperature - base.t0)
        return np.interp(self.kinetic.positions(temperature), self.kinetic.z, self.full_clock)

    def elapsed_at_s(self, s):
        return np.maximum(0., self.full_at_s(np.asarray(s)) - self.anchor)

    def progress(self, elapsed):
        base = self.phase.base
        t, _ = self.kinetic.profile(self.full_clock, elapsed + self.anchor)
        return (t - base.t0) / (base.end_temperature - base.t0)


def fit_exponent(fractions, normalized_times):
    log_s = np.log(fractions / ANCHOR)
    # The exponent is determined by matched fractional temperature and normalized time.
    value = float(np.mean(np.log(normalized_times), axis=0) @ log_s / (log_s @ log_s))
    if not 0. < value < 1.:
        raise ValueError('The fitted induction exponent must correspond to accelerating progress')
    return value


class TwoStageClock:
    def __init__(self, phase, induction, exponent, release):
        if not induction > 0 or not 0 < exponent < 1:
            raise ValueError('Induction time and shape must be positive')
        self.phase, self.induction, self.exponent, self.release = phase, induction, exponent, release

    def profile(self, time):
        time = np.asarray(time, dtype=float)
        progress = np.empty_like(time)
        early = time <= self.induction
        progress[early] = ANCHOR * (np.maximum(time[early], 0.) / self.induction)**(1. / self.exponent)
        progress[~early] = self.release.progress(time[~early] - self.induction)
        base = self.phase.base
        temperature = base.t0 + np.clip(progress, 0., 1.) * (base.end_temperature - base.t0)
        pressure, c = self.phase.at_temperature(temperature)
        return np.column_stack((temperature, chemistry(pressure, c, SPECIES)))

    def landmarks(self, temperatures):
        base = self.phase.base
        s = (temperatures - base.t0) / (base.end_temperature - base.t0)
        return [None if value >= 1. else (self.induction * (max(0., value) / ANCHOR)**self.exponent if value <= ANCHOR
                else self.induction + float(self.release.elapsed_at_s(np.array([value]))[0])) for value in s]

    def audit(self, times):
        values = self.profile(times)
        base, thermo = self.phase.base, self.phase.base.thermo
        t, p, c = values[:, 0], values[:, 1], values[:, 2:]
        initial_atoms = base.c0 @ thermo.atoms
        energy_scale = max(1., abs(base.energy), np.sum(abs(base.initial_u * base.c0)))
        result = dict(mass_rel=float(np.max(abs(c @ thermo.masses / (base.c0 @ thermo.masses) - 1.))),
                      elements_rel=float(np.max(abs(c @ thermo.atoms - initial_atoms) / np.maximum(1., initial_atoms))),
                      energy_rel=float(np.max(abs(np.sum(c * thermo.energies(t), axis=1) - base.energy)) / energy_scale),
                      eos_rel=float(np.max(abs(p / (R * t * c.sum(axis=-1)) - 1.))), min_C=float(c.min()),
                      min_temperature_step_K=float(np.min(np.diff(t))))
        if (result['min_C'] < 0. or result['min_temperature_step_K'] < -1e-8 or result['energy_rel'] > 1e-8
                or max(result['mass_rel'], result['elements_rel']) > 1e-12):
            raise ValueError(f'Invalid two-stage clock: {result}')
        return result
