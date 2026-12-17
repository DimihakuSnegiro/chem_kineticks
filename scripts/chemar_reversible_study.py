"""Separate reversibility from species-set error in the one-step CHEMAR comparison."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from chemar_arrhenius_study import OUTPUT as ARRHENIUS_SOURCE, SOURCE, first_passage
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from chemar_global_reaction import E_SCALE, N_SCALE, ORDERS, R, SPECIES, STOICH, T_STAR, GlobalReaction, Isochore
from chemar_independent_evaluate import write_csv
from chemar_independent_reference import frozen_paths
from chemar_precision_study import read_references
from pilot_arrhenius_fit import STANDARD_PRESSURE
from pilot_dissociation_fit import EquilibriumThermo


OUTPUT = Path('output/dataset_chemar_reversible_v1')
ACTIVE = slice(0, 3)
QUANTITIES = ('T_K', 'P_Pa', 'H2', 'O2', 'H2O', 'OH', 'H', 'O', 'HO2', 'H2O2')


def log_q_over_k(temperature, concentrations, gibbs):
    with np.errstate(divide='ignore'):
        log_activity = np.log(concentrations[..., ACTIVE] * (R * temperature[..., None] / STANDARD_PRESSURE))
    return log_activity @ STOICH[ACTIVE] + (gibbs @ STOICH) / (R * temperature)


class ReversibleReaction:
    def __init__(self, isochore, grid_size=2401):
        self.isochore = isochore
        thermo = isochore.model.thermo

        def concentrations_at(energy):
            extent = (isochore.initial_energy - isochore.c0 @ energy) / (STOICH @ energy)
            return isochore.composition(extent), extent

        def affinity(temperature):
            if temperature <= isochore.t0:
                return -1e6
            temp = np.asarray(temperature)
            energy, gibbs = thermo.energies(temp)
            c, _ = concentrations_at(energy)
            if np.any(c[:2] <= 0):
                return 1e6
            return float(log_q_over_k(temp, c, gibbs))

        self.equilibrium_temperature = brentq(affinity, isochore.t0, isochore.end_temperature, xtol=1e-10)
        equilibrium_energy, equilibrium_gibbs = thermo.energies(np.asarray(self.equilibrium_temperature))
        self.equilibrium_c, self.equilibrium_extent = concentrations_at(equilibrium_energy)
        self.affinity_residual = float(log_q_over_k(np.asarray(self.equilibrium_temperature), self.equilibrium_c,
                                                   equilibrium_gibbs))
        if not 0 < self.equilibrium_extent < isochore.valid_extent or abs(self.affinity_residual) > 1e-8:
            raise ValueError('Invalid equilibrium root for the reversible reaction')

        self.z = 22 * np.linspace(0., 1., grid_size)**1.65
        self.extent = -self.equilibrium_extent * np.expm1(-self.z)
        self.temperature = isochore.solve_temperature(self.extent)
        self.temperature[0] = isochore.t0
        c = isochore.composition(self.extent)
        _, gibbs = thermo.energies(self.temperature)
        drive = -np.expm1(log_q_over_k(self.temperature, c, gibbs))
        if np.any(drive <= 0) or np.any(np.diff(self.temperature) <= 0):
            raise ValueError('The integration grid must approach equilibrium from below')
        self.log_geometry = np.log(self.equilibrium_extent) - self.z - np.log(c[:, :2]) @ ORDERS - np.log(drive)
        self.interpolator = PchipInterpolator(np.r_[self.extent, self.equilibrium_extent],
                                              np.r_[self.temperature, self.equilibrium_temperature])

    def clock(self, parameters):
        log_k, n, energy = parameters
        log_rate = log_k + N_SCALE * n * np.log(self.temperature / T_STAR)
        log_rate -= E_SCALE * energy * (1 / self.temperature - 1 / T_STAR)
        clock = cumulative_simpson(np.exp(self.log_geometry - log_rate), x=self.z, initial=0.)
        if np.any(np.diff(clock) < 0) or not np.isfinite(clock).all():
            raise ValueError('Invalid reversible trajectory clock')
        return clock

    def profile(self, clock, times):
        extent = np.interp(times, clock, self.extent, right=self.equilibrium_extent)
        return self.interpolator(extent), self.isochore.composition(extent)

    def energy_audit(self):
        mid = (self.extent[:-1] + self.extent[1:]) / 2
        extent = np.r_[self.extent, mid, self.equilibrium_extent]
        c = self.isochore.composition(extent)
        t = self.interpolator(extent)
        model = self.isochore.model
        u = np.sum(c * model.energies(t), axis=-1)
        energy_scale = max(1., np.sum(abs(self.isochore.c0 * model.energies(self.isochore.t0))))
        initial_atoms = self.isochore.c0 @ model.atoms
        return dict(energy_rel=float(np.max(abs(u - self.isochore.initial_energy)) / energy_scale),
                    mass_rel=float(np.max(abs(c @ model.masses / (self.isochore.c0 @ model.masses) - 1))),
                    atoms_rel=float(np.max(abs(c @ model.atoms - initial_atoms) / np.maximum(1., initial_atoms))))


def state(temperature, c, names):
    if temperature is None:
        return dict.fromkeys(QUANTITIES)
    species = dict(zip(names, c))
    return dict(T_K=float(temperature), P_Pa=float(R * temperature * np.sum(c)),
                **{name:float(species.get(name, 0.)) for name in QUANTITIES[2:]})


def event_time(isochore, z, clock, limit, temperature):
    energy = isochore.model.energies(temperature)
    extent = (isochore.initial_energy - isochore.c0 @ energy) / (STOICH @ energy)
    if extent >= -limit * np.expm1(-z[-1]):
        return None
    target = -np.log1p(-extent / limit)
    index = int(np.searchsorted(z, target))
    window = slice(max(0, index - 2), min(len(z), index + 2))
    return float(PchipInterpolator(z[window], clock[window])(target))


def front_diagnostics(reference, irreversible, reversible, clock_ir, clock_rev):
    t, temperature = reference[:, :2].T
    rise = temperature[-1] - temperature[0]
    front = np.array([first_passage(t, temperature, temperature[0] + q * rise) for q in np.linspace(.03, .97, 49)])
    t_ref = np.interp(front, t, temperature)
    ir_t, _ = irreversible.profile(clock_ir, front)
    rev_t, _ = reversible.profile(clock_rev, front)
    clipped = irreversible.truncated and front[-1] > clock_ir[-1]
    row = dict(front_irrev_mae_K=None if clipped else float(np.mean(abs(ir_t - t_ref))),
               front_rev_mae_K=float(np.mean(abs(rev_t - t_ref))))
    for label, threshold in [('phase', temperature[0] + .03 * rise), ('ignition', temperature[0] + 400)]:
        target_ir = event_time(irreversible, irreversible.z, clock_ir, irreversible.limit, threshold)
        target_rev = event_time(irreversible, reversible.z, clock_rev, reversible.equilibrium_extent, threshold)
        target_ref = first_passage(t, temperature, threshold)
        row.update({f'{label}_{key}_us': None if value is None else float(1e6 * value)
                    for key, value in [('irrev', target_ir), ('rev', target_rev), ('chemar', target_ref)]})
    return row


def summary_row(group, label, quantity, errors):
    change = np.asarray(errors)
    absolute = abs(change)
    median, p95 = np.percentile(absolute, [50, 95])
    return dict(cohort=group, model=label, quantity=quantity, n=len(change), bias=float(change.mean()),
                median_ae=float(median), mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(change**2))),
                p95_ae=float(p95), max_ae=float(absolute.max()))


def plot(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    palette = {'terminal_irrev': '#ac5136', 'terminal_rev': '#267884', 'full_uv': '#507b45'}
    labels = {'terminal_irrev': 'Необратимая, 1 мс', 'terminal_rev': 'Обратимая, 1 мс', 'full_uv': '8 веществ, UV'}
    t_ref = np.array([r['chemar_T_K'] for r in rows])
    phi = np.array([r['equivalence_ratio'] for r in rows])
    for key in palette:
        values = np.array([np.nan if row[f'{key}_T_K'] is None else row[f'{key}_T_K'] for row in rows])
        axes[0].scatter(phi, values - t_ref, s=15, alpha=.65, c=palette[key], label=labels[key])
    missing = np.array([r['terminal_irrev_T_K'] is None for r in rows])
    axes[0].scatter(phi[missing], 6000 - t_ref[missing], s=25, marker='^', facecolors='none', edgecolors='#ac5136',
                    label='Предел 6000 K')
    axes[0].set(xlabel='Коэффициент избытка топлива φ', ylabel='Отклонение конечной T от CHEMAR, K')
    axes[0].legend(frameon=False, fontsize=8)
    for key, caption in [('eq_rev', 'Глобальная обратимая'), ('full_uv', '8 веществ, UV')]:
        axes[1].scatter(phi, [r[f'{key}_H2O'] - r['chemar_H2O'] for r in rows], s=15, alpha=.65, label=caption)
    axes[1].set(xlabel='Коэффициент избытка топлива φ', ylabel='Отклонение равновесной H₂O, моль/м³')
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.axhline(0, color='.5', lw=.8)
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _, paths = frozen_paths()
    thermo = load_yaml(paths['species'])
    full = EquilibriumThermo(thermo)
    plan = read_json(SOURCE / 'plan.json')
    coeff_path = ARRHENIUS_SOURCE / 'coefficients.json'
    previous = read_json(coeff_path)
    if previous['plan_sha256'] != sha256(SOURCE / 'plan.json') or previous['orders'] != {'H2': 1, 'O2': 1}:
        raise ValueError('The previous kinetic coefficients must use the same states and fixed reaction orders')
    joint = previous['joint']
    parameters = [joint['ln_k_1100'], joint['n'] / N_SCALE, joint['Ea_J_mol'] / (R * E_SCALE)]
    model = GlobalReaction([*thermo['species'], previous['nitrogen_thermo']])
    cases = plan['reference']
    trajectories = read_references(SOURCE, cases)
    initial = np.stack([curve[0] for curve in trajectories])
    initial_u = np.sum(initial[:, 3:] * full.energies(initial[:, 1])[0], axis=1)
    eq_t, eq_c = full.uv(initial[:, 1], initial[:, 3:] @ full.atoms, initial_u)
    rows, convergence = [], []
    for case, raw, full_t, full_c in zip(cases, trajectories, eq_t, eq_c):
        initial_c = np.array([raw[0, full.names.index(name) + 3] if name in full.names else 0. for name in SPECIES])
        irreversible = Isochore(model, raw[0, 1], initial_c)
        reversible = ReversibleReaction(irreversible)
        clock_ir = irreversible.clock(parameters)
        clock_rev = reversible.clock(parameters)
        target = raw[-1, 0:1]
        tf_ir, cf_ir = irreversible.profile(clock_ir, target)
        tf_rev, cf_rev = reversible.profile(clock_rev, target)
        outside = bool(irreversible.truncated and target[0] > clock_ir[-1])
        ref = state(raw[-1, 1], raw[-1, 3:], full.names)
        ref['P_Pa'] = float(raw[-1, 2])
        states = dict(chemar=ref, terminal_irrev=state(None if outside else tf_ir[0], cf_ir[0], SPECIES),
                      terminal_rev=state(tf_rev[0], cf_rev[0], SPECIES),
                      eq_rev=state(reversible.equilibrium_temperature, reversible.equilibrium_c, SPECIES),
                      full_uv=state(full_t, full_c, full.names))
        checks = reversible.energy_audit()
        if checks['energy_rel'] > 1e-7 or max(checks['mass_rel'], checks['atoms_rel']) > 1e-12:
            raise ValueError(f'Conservation failed in case {case["experiment_id"]}: {checks}')
        front = front_diagnostics(raw, irreversible, reversible, clock_ir, clock_rev)
        rows.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], **case['parameters'],
                         horizon_s=float(target[0]), irreversible_outside_thermo=outside,
                         irreversible_conversion_outside_thermo=irreversible.truncated,
                         complete_irrev_T_lower_bound_K=irreversible.end_temperature,
                         reversible_log_q_over_k=reversible.affinity_residual, **checks,
                         **front,
                         **{f'{label}_{key}':value for label, data in states.items() for key, value in data.items()}))
        if case['experiment_id'] in plan['benchmark_ids']:
            fine_ir = Isochore(model, irreversible.t0, initial_c, grid_size=4801)
            fine_rev = ReversibleReaction(fine_ir, grid_size=4801)
            fine = front_diagnostics(raw, fine_ir, fine_rev, fine_ir.clock(parameters), fine_rev.clock(parameters))
            convergence.append(dict(experiment_id=case['experiment_id'], **{
                f'{name}_grid_delta_ns':1000 * (fine[name + '_us'] - front[name + '_us'])
                for name in ('phase_irrev', 'phase_rev', 'ignition_irrev', 'ignition_rev')},
                front_rev_mae_grid_delta_K=fine['front_rev_mae_K'] - front['front_rev_mae_K'],
                front_irrev_mae_grid_delta_K=fine['front_irrev_mae_K'] - front['front_irrev_mae_K']))

    summary = []
    for group in ('all', 'sobol', 'boundary'):
        selected = [row for row in rows if group in ('all', row['cohort'])]
        paired = [row for row in selected if not row['irreversible_outside_thermo']]
        for label, block in [('terminal_irrev', paired), ('terminal_rev_paired', paired), ('terminal_rev', selected),
                             ('eq_rev', selected), ('full_uv', selected)]:
            prefix = label.removesuffix('_paired')
            for key in QUANTITIES:
                summary.append(summary_row(group, label, key, [row[f'{prefix}_{key}'] - row[f'chemar_{key}'] for row in block]))
        summary.append(summary_row(group, 'complete_irrev_lower_bound', 'T_K',
                                   [row['complete_irrev_T_lower_bound_K'] - row['chemar_T_K'] for row in selected]))
    write_csv(OUTPUT / 'cases.csv', rows)
    write_csv(OUTPUT / 'summary.csv', summary)
    write_csv(OUTPUT / 'grid_check.csv', convergence)
    atomic_json(OUTPUT / 'protocol.json', dict(plan_sha256=previous['plan_sha256'], coefficients_sha256=sha256(coeff_path),
                species_sha256=sha256(paths['species']), standard_pressure_Pa=STANDARD_PRESSURE, fixed_parameters=joint,
                reference_size=len(rows)))
    plot(OUTPUT / 'thermodynamic_errors.png', rows)


if __name__ == '__main__':
    main()
