"""Fit a two-stage pilot model with an eight-species equilibrium closure."""

import argparse
import csv
from pathlib import Path

import numpy as np

from pilot_arrhenius_fit import (Batch, ENERGY_SCALE, R, REFERENCE_TEMPERATURE, SPECIES,
                                STANDARD_PRESSURE, load_cases, load_yaml, molar_thermo,
                                score_at_times, summarize)
from pilot_two_stage_fit import REFERENCE_DENSITY, TwoStage, optimize
from chemar_dataset.storage import atomic_json, read_json, sha256


class EquilibriumThermo:
    def __init__(self, thermo):
        species = thermo['species']
        self.names = [sp['name'] for sp in species]
        self.atoms = np.array([[sp['atoms'].get(element, 0) for element in ('H', 'O')] for sp in species])
        self.intervals = [sp['thermo'] for sp in species]
        self.coefficients = np.array([segments[-1]['coefficients'] for segments in self.intervals])
        self.lower = max(segments[0]['T_min'] for segments in self.intervals)
        self.upper = min(segments[-1]['T_max'] for segments in self.intervals)
        self.h2_index = self.names.index('H2')
        self.active_indices = [self.names.index(name) for name in SPECIES]

    def energies(self, temperature):
        if temperature.min() < self.lower or temperature.max() > self.upper:
            raise ValueError('Temperature outside the common CHEMAR thermodynamic range')
        u, g = molar_thermo(temperature, self.coefficients)
        for i, segments in enumerate(self.intervals):
            for segment in segments[:-1]:
                mask = (temperature >= segment['T_min']) & (temperature <= segment['T_max'])
                if np.any(mask):
                    coefficients = np.array([segment['coefficients']])
                    ui, gi = molar_thermo(temperature[mask], coefficients)
                    u[..., i][mask] = ui[:, 0]
                    g[..., i][mask] = gi[:, 0]
        return u, g

    def state(self, temperature, atoms):
        """Equilibrium concentrations at fixed temperature and element densities."""
        u, g = self.energies(temperature)
        chemical_weight = np.log(STANDARD_PRESSURE / (R * temperature[..., None])) - g / (R * temperature[..., None])
        h_count, o_count = self.atoms.T
        oxygen_linear = o_count == 1
        oxygen_quadratic = o_count == 2
        hydrogen, oxygen = np.moveaxis(atoms, -1, 0)

        def composition(log_h):
            factors = np.exp(chemical_weight + log_h[..., None] * h_count)
            linear = factors[..., oxygen_linear].sum(axis=-1)
            quadratic = 2 * factors[..., oxygen_quadratic].sum(axis=-1)
            # At fixed hydrogen potential the oxygen balance is a quadratic in exp(lambda_O).
            oxygen_activity = 2 * oxygen / (linear + np.sqrt(linear**2 + 4 * quadratic * oxygen))
            return factors * oxygen_activity[..., None]**o_count

        upper = 0.5 * (np.log(hydrogen / 2) - chemical_weight[..., self.h2_index])
        lower = upper - 80
        if np.any(np.sum(composition(lower) * h_count, axis=-1) > hydrogen):
            raise ValueError('Could not bracket the equilibrium hydrogen potential')
        for _ in range(53):
            mid = (lower + upper) / 2
            higher = np.sum(composition(mid) * h_count, axis=-1) > hydrogen
            upper = np.where(higher, mid, upper)
            lower = np.where(higher, lower, mid)
        concentrations = composition((lower + upper) / 2)
        return concentrations, u

    def uv(self, t0, atoms, energy):
        low = t0.copy()
        high = np.full_like(t0, self.upper)
        for temperature, sign in ((low, -1), (high, 1)):
            concentrations, u = self.state(temperature, atoms)
            if np.any(sign * (np.sum(concentrations * u, axis=-1) - energy) <= 0):
                raise ValueError('Could not bracket the adiabatic equilibrium temperature')
        for _ in range(49):
            mid = (low + high) / 2
            concentrations, u = self.state(mid, atoms)
            higher = np.sum(concentrations * u, axis=-1) > energy
            high = np.where(higher, mid, high)
            low = np.where(higher, low, mid)
        temperature = (high + low) / 2
        concentrations, _ = self.state(temperature, atoms)
        return temperature, concentrations


class EquilibriumBatch(Batch):
    def __init__(self, cases, thermo, grid_size):
        self.experiments, self.reference = zip(*cases)
        t0 = np.array([ref[0, 1] for ref in self.reference])
        initial = np.zeros((len(cases), len(thermo.names)))
        initial[:, thermo.active_indices] = [ref[0, 3:] for ref in self.reference]
        atoms = initial @ thermo.atoms
        u, _ = thermo.energies(t0)
        energy = np.sum(initial * u, axis=-1)
        self.equilibrium_temperature, self.equilibrium_concentrations = thermo.uv(t0, atoms, energy)
        equilibrium_u, _ = thermo.energies(self.equilibrium_temperature)
        eq_element_error = self.equilibrium_concentrations @ thermo.atoms / atoms - 1
        eq_energy_error = ((np.sum(self.equilibrium_concentrations * equilibrium_u, axis=-1) - energy)
                           / np.maximum(1, np.abs(energy)))

        # The reacting fraction approaches one while the frozen fraction tends to zero.
        fraction_of_rise = -np.expm1(-np.linspace(0, np.sqrt(22), grid_size)**2)
        self.temperature = t0[:, None] + (self.equilibrium_temperature - t0)[:, None] * fraction_of_rise
        equilibrium, u = thermo.state(self.temperature, atoms[:, None, :])
        u_frozen = np.sum(initial[:, None, :] * u, axis=-1)
        u_equilibrium = np.sum(equilibrium * u, axis=-1)
        progress = (u_frozen - energy[:, None]) / (u_frozen - u_equilibrium)
        progress[:, 0] = 0
        if np.any(progress >= 1) or np.any(np.diff(progress, axis=1) <= 0):
            raise ValueError('Progress must strictly increase towards equilibrium')
        concentrations = (1 - progress[..., None]) * initial[:, None, :] + progress[..., None] * equilibrium
        self.concentrations = concentrations[..., thermo.active_indices]
        self.pressure = R * self.temperature * concentrations.sum(axis=-1)
        self.z = -np.log1p(-progress)

        h2, o2 = initial[:, thermo.active_indices[:2]].T
        # At f=0 this normalization keeps the same initial concentration order as the previous heat step.
        concentration_factor = h2 * np.sqrt(o2) / np.minimum(h2, 2 * o2)
        self.time_integrand = 1 / concentration_factor[:, None]
        self.log_t_ratio = np.log(self.temperature / REFERENCE_TEMPERATURE)
        self.inv_t_scaled = ENERGY_SCALE * (1 / self.temperature - 1 / REFERENCE_TEMPERATURE)
        element_error = concentrations @ thermo.atoms / atoms[:, None, :] - 1
        energy_error = (np.sum(concentrations * u, axis=-1) - energy[:, None]) / np.maximum(1, np.abs(energy[:, None]))
        self.element_relative_error = max(float(np.max(np.abs(element_error))), float(np.max(np.abs(eq_element_error))))
        self.energy_relative_error = max(float(np.max(np.abs(energy_error))), float(np.max(np.abs(eq_energy_error))))
        if max(self.element_relative_error, self.energy_relative_error) > 1e-9:
            raise ValueError('The dissociation closure violates conservation')
        self.prepare_targets()


def plot_test(output, new, old, timeline, old_timeline):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    before = np.array([np.interp(ref[-1, 0], old_timeline[i], old.temperature[i])
                       for i, ref in enumerate(new.reference)])
    after = np.array([np.interp(ref[-1, 0], timeline[i], new.temperature[i])
                      for i, ref in enumerate(new.reference)])
    observed = np.array([ref[-1, 1] for ref in new.reference])
    low, high = observed.min() - 25, before.max() + 25
    axes[0].plot([low, high], [low, high], color='#848d99', lw=1, ls=':')
    axes[0].scatter(observed, before, marker='x', color='#a74b30', label='Прежняя модель')
    axes[0].scatter(observed, after, facecolors='none', edgecolors='#267094', label='С диссоциацией')
    axes[0].set(xlim=(low, high), ylim=(low, high), xlabel='CHEMAR при 1 мс, K', ylabel='Модель при 1 мс, K')
    axes[0].legend(frameon=False, loc='center right')
    i = int(np.argsort(new.target_times[:, 0])[len(new.reference) // 2])
    ref = new.reference[i]
    end = 2 * new.target_times[i, 0] * 1e6
    axes[1].plot(ref[:, 0] * 1e6, ref[:, 1], color='#141a24', label='CHEMAR')
    for t, temperature, color, label in ((old_timeline[i], old.temperature[i], '#a74b30', 'Прежняя модель'),
                                         (timeline[i], new.temperature[i], '#267094', 'С диссоциацией')):
        display_time = np.r_[0., t[t * 1e6 < end] * 1e6, end]
        axes[1].plot(display_time, np.interp(display_time * 1e-6, t, temperature), color=color, label=label)
    axes[1].set(xlim=(0, end), xlabel='Время, мкс', ylabel='Температура, K',
                title=f'Тестовый опыт {new.experiments[i]["experiment_id"]}')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(output / 'held_out_temperature.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--baseline', type=Path, default=Path('output/dataset_pilot_two_stage_fit/comparison.json'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_dissociation_fit'))
    args = parser.parse_args()
    thermo_path = args.source / 'snapshot/species.yaml'
    manifest_hash = sha256(args.source / 'manifest.json')
    thermo_hash = sha256(thermo_path)
    baseline = read_json(args.baseline)
    if baseline['pilot_manifest_sha256'] != manifest_hash or baseline['pilot_species_sha256'] != thermo_hash:
        raise ValueError('The prior fit must use the same pilot and thermodynamic data')
    species = load_yaml(thermo_path)
    thermo = EquilibriumThermo(species)
    cases = list(load_cases(args.source))
    test_cases = [case for case in cases if case[0]['split'] == 'test']
    if [exp['experiment_id'] for exp, _ in test_cases] != baseline['holdout_experiment_ids']:
        raise ValueError('The test holdout differs from the previous two-stage fit')
    test = TwoStage(EquilibriumBatch(test_cases, thermo, 1401))
    uv_errors = test.batch.equilibrium_temperature - np.array([ref[-1, 1] for ref in test.batch.reference])
    print('UV equilibrium test temperature errors [K]:', uv_errors.tolist(), flush=True)
    train = TwoStage(EquilibriumBatch([case for case in cases if case[0]['split'] == 'train'], thermo, 1401))
    validation = TwoStage(EquilibriumBatch([case for case in cases if case[0]['split'] == 'validation'], thermo, 1401))
    fine = TwoStage(EquilibriumBatch(test_cases, thermo, 2801))

    old = TwoStage(Batch(test_cases, species, 1401))
    previous = baseline['models'][baseline['selected_two_stage']]['parameters']
    induction, heat = previous['induction'], previous['heat_release']
    old_parameters = np.array([np.log(induction['k_ref_s_inv']), induction['E_over_R_K'] / ENERGY_SCALE,
                               induction['density_order'], induction['phi_order'], np.log(heat['k_ref']),
                               heat['beta'], heat['E_over_R_K'] / ENERGY_SCALE])
    old_timeline = old.predict(old_parameters)
    old_rows = list(score_at_times(old.batch, old_timeline, 'previous three-species model'))
    models, timelines = {}, {}
    for label, fit_beta in [('beta fixed at zero', False), ('beta fitted', True)]:
        parameters, fitted = optimize(train, fit_beta)
        timelines[label] = test.predict(parameters)
        residuals = validation.batch.residuals_at_times(validation.predict(parameters))
        coarse = test.batch.landmarks(timelines[label])
        refined = fine.batch.landmarks(fine.predict(parameters))
        models[label] = dict(parameters=fitted, validation_objective_per_experiment=float(residuals @ residuals / len(validation.batch.experiments)),
                             max_quadrature_refinement_relative_change=float(np.max(np.abs(coarse / refined - 1))))
        print(label, fitted['induction'], fitted['heat_release'], flush=True)
    selected = min(models, key=lambda label: models[label]['validation_objective_per_experiment'])

    args.output.mkdir(parents=True, exist_ok=True)
    terminal = []
    for i, original in enumerate(old_rows):
        reference = test.batch.reference[i]
        t_end, t_true = reference[-1, :2]
        equilibrium_t = test.batch.equilibrium_temperature[i]
        terminal.append(dict(experiment_id=original['experiment_id'], time_s=t_end, chemar_T_K=t_true,
                             previous_T_K=t_true + original['final_T_error_K'], equilibrium_T_K=equilibrium_t,
                             **{f'equilibrium_c_{name}_mol_m3': test.batch.equilibrium_concentrations[i, j]
                                for j, name in enumerate(thermo.names)}))
    predictions = list(old_rows)
    for label, timeline in timelines.items():
        rows = list(score_at_times(test.batch, timeline, label))
        models[label]['test_metrics'] = summarize(rows)
        models[label]['test_cases_past_equilibrium_grid_at_1ms'] = int(sum(
            t[-1] <= ref[-1, 0] for t, ref in zip(timeline, test.batch.reference)))
        models[label]['max_time_to_near_equilibrium_s'] = float(np.max(timeline[:, -1]))
        predictions.extend(rows)
        for i, row in enumerate(rows):
            terminal[i][f'{label}_T_K'] = terminal[i]['chemar_T_K'] + row['final_T_error_K']
    for name, rows in [('test_predictions.csv', predictions), ('test_terminal.csv', terminal)]:
        with (args.output / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic_json(args.output / 'comparison.json', dict(
        pilot_manifest_sha256=manifest_hash, species_sha256=thermo_hash, baseline_sha256=sha256(args.baseline),
        species=thermo.names, test_ids=baseline['holdout_experiment_ids'],
        selected_model=selected, selected_on='original validation split',
        fit_targets=baseline['fit_targets'], heat_pre_exponential_units=baseline['heat_pre_exponential_units'],
        reference_temperature_K=REFERENCE_TEMPERATURE, reference_density_kg_m3=REFERENCE_DENSITY,
        closure='c=(1-f)*c_initial+f*c_eq(T, element densities); temperature from constant U/V',
        heat_progress='df/dt=k(T)*c_H2,0*sqrt(c_O2,0)/min(c_H2,0,2*c_O2,0)*(1-f)',
        previous_test_metrics=summarize(old_rows), models=models,
        uv_test_median_absolute_error_K=float(np.median(abs(uv_errors))),
        uv_test_max_absolute_error_K=float(np.max(abs(uv_errors))),
        max_relative_element_error=max(b.batch.element_relative_error for b in (train, validation, test, fine)),
        max_relative_energy_error=max(b.batch.energy_relative_error for b in (train, validation, test, fine))))
    plot_test(args.output, test.batch, old.batch, timelines[selected], old_timeline)


if __name__ == '__main__':
    main()
