"""Adiabatic constant-volume 2 H2 + O2 -> 2 H2O global reaction."""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from pilot_arrhenius_fit import R
from pilot_dissociation_fit import EquilibriumThermo


SPECIES = ('H2', 'O2', 'H2O', 'N2')
STOICH = np.array([-2., -1., 2., 0.])
ORDERS = (1., 1.)
T_STAR = 1100.
N_SCALE = 10.
E_SCALE = 10000.


def coefficients(parameters):
    log_k, scaled_n, scaled_e = parameters
    n = N_SCALE * scaled_n
    energy = E_SCALE * scaled_e * R
    return dict(ln_A=float(log_k - n * np.log(T_STAR) + energy / (R * T_STAR)),
                n=float(n), Ea_J_mol=float(energy), ln_k_1100=float(log_k))


class GlobalReaction:
    def __init__(self, species):
        entries = {entry['name']: entry for entry in species}
        selected = [entries[name] for name in SPECIES]
        self.thermo = EquilibriumThermo({'species': selected})
        self.masses = np.array([entry['molar_mass_kg_mol'] for entry in selected])
        self.atoms = np.array([[entry['atoms'].get(symbol, 0) for symbol in ('H', 'O', 'N')]
                               for entry in selected])

    def energies(self, temperature):
        return self.thermo.energies(np.asarray(temperature))[0]


class Isochore:
    def __init__(self, model, temperature, concentrations, grid_size=2401):
        self.model = model
        self.t0 = float(temperature)
        self.c0 = np.asarray(concentrations, dtype=float)
        if self.c0.shape != (4,) or not np.isfinite(self.c0).all() or np.any(self.c0 < 0):
            raise ValueError('Expected nonnegative initial concentrations for H2, O2, H2O, N2')
        self.limit = min(self.c0[0] / 2, self.c0[1])
        if self.limit <= 0:
            raise ValueError('Both reactants must be present')
        self.initial_energy = float(self.c0 @ model.energies(self.t0))
        cap_energy = model.energies(model.thermo.upper)
        self.truncated = bool(self.composition(self.limit) @ cap_energy < self.initial_energy)
        self.valid_extent = (float((self.initial_energy - self.c0 @ cap_energy) / (STOICH @ cap_energy))
                             if self.truncated else self.limit)
        z_max = -np.log1p(-self.valid_extent / self.limit) if self.truncated else 36.
        self.z = z_max * np.linspace(0., 1., grid_size)**1.65
        self.extent = -self.limit * np.expm1(-self.z)
        self.temperature = self.solve_temperature(self.extent)
        self.temperature[0] = self.t0
        self.end_temperature = (model.thermo.upper if self.truncated else
                                float(self.solve_temperature(np.array([self.limit]))[0]))

        extent, indices = np.unique(self.extent, return_index=True)
        if extent[-1] < self.valid_extent:
            extent = np.r_[extent, self.valid_extent]
            temps = np.r_[self.temperature[indices], self.end_temperature]
        else:
            temps = self.temperature[indices]
        self.temperature_at_extent = PchipInterpolator(extent, temps)
        self.log_t = N_SCALE * np.log(self.temperature / T_STAR)
        self.inverse_t = E_SCALE * (1. / self.temperature - 1. / T_STAR)
        c = self.composition(self.extent)
        # Use the unrounded remaining extent for the near-depletion rate.
        residual = np.maximum(self.c0[:2] + self.limit * STOICH[:2], 0.)
        active = residual - STOICH[:2] * (self.limit * np.exp(-self.z[:, None]))
        if np.min(c) < -1e-12:
            raise ValueError('Negative concentration on the stoichiometric line')
        self.log_integrand = np.log(self.limit) - self.z - np.log(active) @ ORDERS

    def composition(self, extent):
        return self.c0 + np.asarray(extent)[..., None] * STOICH

    def solve_temperature(self, extent):
        c = self.composition(extent)
        lo = np.full(extent.shape, self.t0)
        hi = np.full(extent.shape, self.model.thermo.upper)
        for _ in range(43):
            mid = (lo + hi) / 2
            high = np.sum(c * self.model.energies(mid), axis=-1) > self.initial_energy
            lo = np.where(high, lo, mid)
            hi = np.where(high, mid, hi)
        return (lo + hi) / 2

    def clock(self, parameters):
        log_k, n, energy = parameters
        integrand = np.exp(self.log_integrand - log_k - n * self.log_t + energy * self.inverse_t)
        return cumulative_simpson(integrand, x=self.z, initial=0.)

    def profile(self, clock, times):
        # The evaluation uses the same clock at very early and near-terminal times.
        extent = np.interp(times, clock, self.extent, right=self.valid_extent)
        return self.temperature_at_extent(extent), self.composition(extent)

    def positions(self, targets):
        if np.any(targets > self.end_temperature) or np.any(targets < self.t0):
            raise ValueError('A timing landmark lies outside the global-reaction temperature interval')
        return np.interp(targets, self.temperature, self.z)

    def conservation(self):
        mid = (self.extent[1:] + self.extent[:-1]) / 2
        extent = np.r_[self.extent, mid, self.valid_extent]
        c = self.composition(extent)
        temperature = self.temperature_at_extent(extent)
        u = self.model.energies(temperature)
        energy_scale = max(abs(self.initial_energy), np.sum(abs(self.c0 * self.model.energies(self.t0))), 1.)
        initial_atoms = self.c0 @ self.model.atoms
        return dict(mass_rel=float(np.max(abs(c @ self.model.masses / (self.c0 @ self.model.masses) - 1))),
                    atoms_rel=float(np.max(abs(c @ self.model.atoms - initial_atoms) / np.maximum(1., initial_atoms))),
                    energy_rel=float(np.max(abs(np.sum(c * u, axis=-1) - self.initial_energy)) / energy_scale),
                    minimum_C=float(c.min()))
