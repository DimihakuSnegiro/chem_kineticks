"""Adiabatic, seven-species CHEMAR M2 phase path, with inert nitrogen."""

import numpy as np
from scipy.optimize import brentq

from pilot_arrhenius_fit import R
from pilot_dissociation_fit import EquilibriumThermo


SPECIES = ('H2', 'O2', 'H2O', 'H', 'O', 'OH', 'N2')
LIMITS = dict(mass_rel=1e-12, elements_rel=1e-12, energy_rel=1e-8)


class M2Thermo:
    def __init__(self, species):
        lookup = {s['name']:s for s in species}
        entries = [lookup[name] for name in SPECIES]
        self.reactive = EquilibriumThermo({'species': entries[:-1]})
        self.thermo = EquilibriumThermo({'species': entries})
        self.masses = np.array([entry['molar_mass_kg_mol'] for entry in entries])
        self.atoms = np.array([[entry['atoms'].get(symbol, 0) for symbol in ('H', 'O', 'N')] for entry in entries])

    def energies(self, temperature):
        return self.thermo.energies(np.asarray(temperature))[0]

    def uv(self, t0, c0, energy):
        atoms = c0[:-1] @ self.reactive.atoms
        if c0[-1] == 0:
            temperature, concentrations = self.reactive.uv(np.asarray(t0), atoms, np.asarray(energy))
            return float(temperature), np.r_[concentrations, 0.]

        def gas(temperature):
            concentrations, _ = self.reactive.state(np.asarray(temperature), atoms)
            return np.r_[concentrations, c0[-1]]

        def residual(temperature):
            return gas(temperature) @ self.energies(temperature) - energy

        temperature = brentq(residual, t0, self.thermo.upper, xtol=1e-10)
        return temperature, gas(temperature)


class M2Phase:
    def __init__(self, thermo, t0, c0):
        self.thermo = thermo
        self.t0 = float(t0)
        self.c0 = np.asarray(c0, dtype=float)
        if (self.c0.shape != (len(SPECIES),) or not np.isfinite(self.c0).all() or np.any(self.c0 < 0)
                or np.any(self.c0 @ thermo.atoms[:, :2] <= 0)):
            raise ValueError('M2 requires nonnegative concentrations and positive H and O inventories')
        self.initial_u = thermo.energies(self.t0)
        self.energy = self.c0 @ self.initial_u
        self.end_temperature, self.equilibrium = thermo.uv(self.t0, self.c0, self.energy)
        if not self.t0 < self.end_temperature <= thermo.thermo.upper:
            raise ValueError('M2 requires an exothermic UV phase path in the thermodynamic range')
        self.delta = self.equilibrium - self.c0

    def concentrations(self, q):
        q = np.asarray(q, dtype=float)
        if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError('M2 extent lies outside [0, 1]')
        return (1. - q[..., None]) * self.c0 + q[..., None] * self.equilibrium

    def at_q(self, q):
        q = np.asarray(q, dtype=float)
        c = self.concentrations(q)
        lo, hi = np.full(q.shape, self.t0), np.full(q.shape, self.end_temperature)
        for _ in range(44):
            mid = (lo + hi) / 2
            high = np.sum(c * self.thermo.energies(mid), axis=-1) > self.energy
            hi = np.where(high, mid, hi)
            lo = np.where(high, lo, mid)
        temperature = np.where(q == 0, self.t0, np.where(q == 1, self.end_temperature, (lo + hi) / 2))
        return temperature, R * temperature * c.sum(axis=-1), c

    def at_temperature(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        if not np.isfinite(temperature).all() or np.any((temperature < self.t0) | (temperature > self.end_temperature)):
            raise ValueError('Temperature lies outside the reachable M2 interval')
        u = self.thermo.energies(temperature)
        denominator = u @ self.delta
        if np.any(denominator >= 0):
            raise ValueError('M2 conversion does not release internal energy at the requested temperature')
        q = (self.energy - u @ self.c0) / denominator
        if np.any((q < -1e-10) | (q > 1 + 1e-10)):
            raise ValueError('Computed M2 extent is outside the physical interval')
        c = self.concentrations(np.clip(q, 0., 1.))
        return R * temperature * c.sum(axis=-1), c

    def audit(self, grid_size=513):
        q = np.linspace(0., 1., grid_size)
        temperature, pressure, c = self.at_q(q)
        middle_q = (q[1:] + q[:-1]) / 2
        middle_t, middle_p, middle_c = self.at_q(middle_q)
        fine_t, _, fine_c = self.at_q(np.linspace(0., 1., 2 * grid_size - 1))
        between_temperature = np.interp(middle_q, q, temperature)
        roundtrip_p, roundtrip_c = self.at_temperature(middle_t)
        atom_initial = self.c0 @ self.thermo.atoms
        energy_scale = max(1., abs(self.energy), np.sum(abs(self.c0 * self.initial_u)))
        all_c = np.vstack((c, middle_c))
        all_t = np.r_[temperature, middle_t]
        result = dict(
            mass_rel=float(np.max(abs((all_c @ self.thermo.masses) / (self.c0 @ self.thermo.masses) - 1))),
            elements_rel=float(np.max(abs(all_c @ self.thermo.atoms - atom_initial) / np.maximum(1., atom_initial))),
            H_rel=float(np.max(abs(all_c @ self.thermo.atoms[:, 0] - atom_initial[0]) / max(1., atom_initial[0]))),
            O_rel=float(np.max(abs(all_c @ self.thermo.atoms[:, 1] - atom_initial[1]) / max(1., atom_initial[1]))),
            N_rel=float(np.max(abs(all_c @ self.thermo.atoms[:, 2] - atom_initial[2]) / max(1., atom_initial[2]))),
            energy_rel=float(np.max(abs(np.sum(all_c * self.thermo.energies(all_t), axis=-1) - self.energy)) / energy_scale),
            eos_rel=float(np.max(abs(pressure / (R * temperature * c.sum(axis=-1)) - 1))),
            min_C_mol_m3=float(all_c.min()), min_T_K=float(all_t.min()), max_T_K=float(all_t.max()),
            min_fine_T_step_K=float(np.min(np.diff(fine_t))),
            grid_temperature_delta_K=float(np.max(abs(temperature - fine_t[::2]))),
            grid_midpoint_interpolation_T_delta_K=float(np.max(abs(between_temperature - fine_t[1::2]))),
            midpoint_solve_grid_delta_K=float(np.max(abs(middle_t - fine_t[1::2]))),
            grid_concentration_delta_mol_m3=float(np.max(abs(c - fine_c[::2]))),
            inverse_concentration_delta_mol_m3=float(np.max(abs(middle_c - roundtrip_c))),
            inverse_pressure_delta_Pa=float(np.max(abs(middle_p - roundtrip_p))),
            nitrogen_drift_mol_m3=float(np.max(abs(all_c[:, -1] - self.c0[-1]))),
        )
        if (any(result[name] > limit for name, limit in LIMITS.items()) or result['min_C_mol_m3'] < 0
                or result['min_fine_T_step_K'] <= 0 or not np.array_equal(c[0], self.c0)
                or not np.array_equal(c[-1], self.equilibrium) or result['inverse_concentration_delta_mol_m3'] > 1e-8):
            raise ValueError(f'M2 conservation, monotonicity or endpoint check failed: {result}')
        return result
