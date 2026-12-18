"""Conservative piecewise-linear phase geometry for the seven-species CHEMAR M2.1."""

import numpy as np

from chemar_m2 import M2Phase, LIMITS, SPECIES
from pilot_arrhenius_fit import R
from pilot_heat_release_fit import project_composition


def project_nodes(base, temperature, prior):
    """Project a positive prior onto H/O and energy at each assigned temperature."""
    thermo = base.thermo
    atoms = base.c0 @ thermo.atoms
    size = atoms[:2].sum()
    u = thermo.energies(temperature)
    _, admissible = base.at_temperature(temperature)
    features = np.concatenate((np.broadcast_to(thermo.atoms[:6, :2], (*temperature.shape, 6, 2)),
                               u[:, :6, None] / 1e5), axis=-1)
    target = np.column_stack((np.broadcast_to(atoms[:2], (len(temperature), 2)),
                              (base.energy - base.c0[-1] * u[:, -1]) / 1e5)) / size
    positive = (.99999 * np.maximum(prior[:, :6], 0.) + .00001 * admissible[:, :6]) / size
    projected = project_composition(positive, features, target)
    # Remove the final floating-point residual using the three abundant stable species.
    residual = target - np.einsum('ni,nij->nj', projected, features)
    correction = np.linalg.solve(features[:, :3, :].swapaxes(1, 2), residual[..., None])[..., 0]
    projected[:, :3] += correction
    concentrations = np.column_stack((projected * size, np.full(len(temperature), base.c0[-1])))
    if not np.isfinite(concentrations).all() or np.any(concentrations < 0):
        raise ValueError('The conservative projection returned an inadmissible concentration')
    return concentrations


def invert_segment(temperature, u, energy, left, right):
    delta = right - left
    denominator = u @ delta
    if np.any(denominator >= 0):
        raise ValueError('A phase segment fails the internal-energy monotonicity condition')
    fraction = (energy - u @ left) / denominator
    if np.any((fraction < -2e-10) | (fraction > 1 + 2e-10)):
        raise ValueError('A temperature lies outside the physical segment')
    f = np.clip(fraction, 0., 1.)[:, None]
    c = (1 - f) * left + f * right
    return R * temperature * c.sum(axis=1), c


class M21Phase:
    def __init__(self, base: M2Phase, fractions, prior):
        self.base = base
        self.q_nodes = np.r_[0., fractions, 1.]
        if not np.all(np.diff(self.q_nodes) > 0):
            raise ValueError('Phase nodes must lie strictly between zero and one and be ordered')
        self.temperature_nodes = base.t0 + self.q_nodes * (base.end_temperature - base.t0)
        interior = project_nodes(base, self.temperature_nodes[1:-1], prior)
        self.nodes = np.vstack((base.c0, interior, base.equilibrium))

    def at_temperature(self, temperature, u=None):
        temperature = np.asarray(temperature)
        if np.any(~np.isfinite(temperature)) or np.any((temperature < self.temperature_nodes[0] - 1e-9)
                                                      | (temperature > self.temperature_nodes[-1] + 1e-9)):
            raise ValueError('Temperature outside the M2.1 phase domain')
        temperature = np.clip(temperature, self.temperature_nodes[0], self.temperature_nodes[-1])
        if u is None:
            u = self.base.thermo.energies(temperature)
        segment = np.minimum(np.searchsorted(self.temperature_nodes[1:], temperature, side='right'), len(self.nodes) - 2)
        c = np.empty((len(temperature), len(SPECIES)))
        p = np.empty(len(temperature))
        for index in np.unique(segment):
            keep = segment == index
            p[keep], c[keep] = invert_segment(temperature[keep], u[keep], self.base.energy,
                                              self.nodes[index], self.nodes[index + 1])
        return p, c

    def at_q(self, q):
        q = np.asarray(q, dtype=float)
        if np.any(~np.isfinite(q)) or np.any((q < 0.) | (q > 1.)):
            raise ValueError('M2.1 phase variable outside [0, 1]')
        index = np.minimum(np.searchsorted(self.q_nodes[1:], q, side='right'), len(self.nodes) - 2)
        f = (q - self.q_nodes[index]) / (self.q_nodes[index + 1] - self.q_nodes[index])
        c = (1 - f[..., None]) * self.nodes[index] + f[..., None] * self.nodes[index + 1]
        left, right = self.temperature_nodes[index].copy(), self.temperature_nodes[index + 1].copy()
        for _ in range(44):
            mid = (left + right) / 2
            above = np.sum(c * self.base.thermo.energies(mid), axis=-1) > self.base.energy
            right = np.where(above, mid, right)
            left = np.where(above, left, mid)
        temperature = np.where(q == 0., self.base.t0, np.where(q == 1., self.base.end_temperature, (left + right) / 2))
        return temperature, R * temperature * c.sum(axis=-1), c

    def audit(self):
        # Include all knots and the interior of every individual segment.
        q = np.unique(np.concatenate([np.linspace(a, b, 129) for a, b in zip(self.q_nodes[:-1], self.q_nodes[1:])]))
        temperature, p, c = self.at_q(q)
        thermo = self.base.thermo
        atoms = self.base.c0 @ thermo.atoms
        energy_scale = max(1., abs(self.base.energy), np.sum(abs(self.base.initial_u * self.base.c0)))
        _, reverse_c = self.at_temperature(temperature)
        atom_error = np.max(abs(c @ thermo.atoms - atoms) / np.maximum(1., atoms), axis=0)
        metrics = dict(mass_rel=float(np.max(abs((c @ thermo.masses) / (self.base.c0 @ thermo.masses) - 1))),
                       elements_rel=float(atom_error.max()), H_rel=float(atom_error[0]), O_rel=float(atom_error[1]), N_rel=float(atom_error[2]),
                       energy_rel=float(np.max(abs(np.sum(c * thermo.energies(temperature), axis=1) - self.base.energy)) / energy_scale),
                       eos_rel=float(np.max(abs(p / (R * temperature * c.sum(axis=-1)) - 1))),
                       min_concentration=float(c.min()), min_T_K=float(temperature.min()), max_T_K=float(temperature.max()),
                       min_temperature_increment_K=float(np.min(np.diff(temperature))),
                       inverse_delta_mol_m3=float(np.max(abs(c - reverse_c))), sampled_q_values=len(q))
        if (any(metrics[key] > limit for key, limit in LIMITS.items()) or metrics['min_concentration'] < 0.
                or metrics['min_temperature_increment_K'] <= 0. or metrics['inverse_delta_mol_m3'] > 1e-8
                or not np.array_equal(c[0], self.base.c0) or not np.array_equal(c[-1], self.base.equilibrium)):
            raise ValueError(f'Invalid M2.1 phase path: {metrics}')
        return metrics
