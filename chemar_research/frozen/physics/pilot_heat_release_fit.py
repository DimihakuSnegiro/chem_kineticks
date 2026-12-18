"""Refine heat release on the CHEMAR pilot with a conservative progress table."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import PchipInterpolator

from pilot_arrhenius_fit import Batch, ENERGY_SCALE, R, REFERENCE_TEMPERATURE, score_at_times, summarize
from pilot_dissociation_fit import EquilibriumBatch, EquilibriumThermo
from pilot_two_stage_fit import REFERENCE_DENSITY, TwoStage
from chemar_dataset.analysis import records, trajectory_path
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256


TIMING_NODES = np.array([0., .03, .06, .10, .17, .25, .35, .5, .65, .75, .85, .92, .96, .985, .995, .999])


def load_composition_cases(root, thermo):
    columns = ['time_s', 'temperature_K', 'pressure_Pa', *(f'c_{name}_mol_m3' for name in thermo.names)]
    for experiment, meta in records(root):
        if meta.get('status') != 'success':
            raise ValueError(f'Incomplete pilot case {experiment["experiment_id"]}')
        table = pq.read_table(trajectory_path(root, experiment), columns=columns)
        yield experiment, np.column_stack([table[column].to_numpy() for column in columns])


def inputs(experiments):
    parameters = [experiment['parameters'] for experiment in experiments]
    t0 = np.array([p['temperature_K'] for p in parameters])
    rho = np.array([p['density_kg_m3'] for p in parameters])
    phi = np.array([p['equivalence_ratio'] for p in parameters])
    return np.column_stack((-(1 / t0 - 1 / REFERENCE_TEMPERATURE) * ENERGY_SCALE,
                            np.log(rho / REFERENCE_DENSITY), np.log(phi)))


def basis(x, degree):
    # Centering also gives each of the pilot's three axes a comparable scale.
    x = x / np.array([1., .17, .2])
    a, b, c = x.T
    terms = [np.ones_like(a), a, b, c]
    if degree >= 2:
        terms += [a*a, b*b, c*c, a*b, a*c, b*c]
    if degree >= 3:
        terms += [a*a*a, b*b*b, c*c*c, a*a*b, a*a*c, a*b*b, b*b*c, a*c*c, b*c*c, a*b*c]
    return np.column_stack(terms)


def ridge(design, targets):
    # The intercept is free. A small fixed penalty limits extrapolation at the box edges.
    penalty = np.eye(design.shape[1]) * .001
    penalty[0, 0] = 0
    return np.linalg.solve(design.T @ design + penalty, design.T @ targets)


def first_passage(reference, temperatures):
    peak, index = np.unique(np.maximum.accumulate(reference[:, 1]), return_index=True)
    right = np.clip(np.searchsorted(peak, temperatures), 1, len(peak) - 1)
    if np.any(temperatures > peak[-1]):
        raise ValueError('A training progress knot lies beyond the saved temperature rise')
    upper = index[right]
    # The adjacent saved point just before a new record is its interpolation partner.
    lower = upper - 1
    fraction = (temperatures - reference[lower, 1]) / (reference[upper, 1] - reference[lower, 1])
    return reference[lower, 0] + np.clip(fraction, 0, 1) * (reference[upper, 0] - reference[lower, 0])


def project_composition(prior, features, target):
    """Minimum relative-entropy correction for H/O and internal-energy constraints."""
    log_prior = np.log(prior)
    potential = np.zeros_like(target)

    def evaluate(parameter):
        concentrations = np.exp(log_prior + np.einsum('...ij,...j->...i', features, parameter))
        residual = np.einsum('...i,...ij->...j', concentrations, features) - target
        return concentrations, residual

    for _ in range(34):
        concentrations, residual = evaluate(potential)
        norm = np.linalg.norm(residual, axis=-1)
        if norm.max() < 2e-12:
            return concentrations
        hessian = np.einsum('...i,...ij,...ik->...jk', concentrations, features, features)
        step = np.linalg.solve(hessian, residual[..., None])[..., 0]
        change = np.einsum('...ij,...j->...i', features, step)
        scale = np.minimum(1, 3 / np.maximum(3, np.max(np.abs(change), axis=-1)))
        for _ in range(16):
            trial = potential - scale[..., None] * step
            _, trial_residual = evaluate(trial)
            worse = (np.linalg.norm(trial_residual, axis=-1) > norm) & (norm > 2e-12)
            if not np.any(worse):
                break
            scale = np.where(worse, .5 * scale, scale)
        else:
            raise ValueError('Could not improve the conservative composition projection')
        potential = np.where((norm > 2e-12)[..., None], trial, potential)
    raise ValueError('The conservative composition projection did not converge')


class FrontStates(Batch):
    def __init__(self, cases, thermo, grid):
        self.experiments, self.full_reference = zip(*cases)
        self.reference = tuple(ref[:, [0, 1, 2, *(3 + j for j in thermo.active_indices)]]
                               for ref in self.full_reference)
        self.inputs = inputs(self.experiments)
        t0 = np.array([ref[0, 1] for ref in self.full_reference])
        self.initial = np.array([ref[0, 3:] for ref in self.full_reference])
        self.atoms = self.initial @ thermo.atoms
        self.atom_scale = self.atoms.sum(axis=1)
        u, _ = thermo.energies(t0)
        self.energy = np.sum(self.initial * u, axis=-1)
        end_t, self.equilibrium = thermo.uv(t0, self.atoms, self.energy)
        self.rise = end_t - t0
        self.grid = grid
        self.temperature = t0[:, None] + self.rise[:, None] * grid[None, :]
        interior = self.temperature[:, 1:-1]
        eq, self.u = thermo.state(interior, self.atoms[:, None, :])
        frozen_energy = np.sum(self.initial[:, None, :] * self.u, axis=-1)
        eq_energy = np.sum(eq * self.u, axis=-1)
        fraction = (frozen_energy - self.energy[:, None]) / (frozen_energy - eq_energy)
        self.fallback = (1 - fraction[..., None]) * self.initial[:, None, :] + fraction[..., None] * eq
        self.features = np.concatenate((np.broadcast_to(thermo.atoms, (*interior.shape, len(thermo.names), 2)),
                                        self.u[..., None] / 1e5), axis=-1)
        target = np.column_stack((self.atoms, self.energy / 1e5)) / self.atom_scale[:, None]
        self.target = np.broadcast_to(target[:, None, :], (*interior.shape, 3))
        self.active_indices = thermo.active_indices
        self.thermo_atoms = thermo.atoms

    def species_training_data(self):
        normalized = []
        for ref, temperatures, scale in zip(self.full_reference, self.temperature[:, 1:-1], self.atom_scale):
            times = first_passage(ref, temperatures)
            normalized.append(np.column_stack([np.interp(times, ref[:, 0], c) for c in ref[:, 3:].T]) / scale)
        return np.array(normalized)

    def set_composition(self, normalized):
        fallback = self.fallback / self.atom_scale[:, None, None]
        prior = .999 * np.maximum(normalized, 0) + .001 * fallback
        interior = project_composition(prior, self.features, self.target) * self.atom_scale[:, None, None]
        concentrations = np.concatenate((self.initial[:, None, :], interior, self.equilibrium[:, None, :]), axis=1)
        self.full_concentrations = concentrations
        self.concentrations = concentrations[..., self.active_indices]
        self.pressure = R * self.temperature * concentrations.sum(axis=2)
        self.element_error = float(np.max(np.abs(concentrations @ self.thermo_atoms / self.atoms[:, None, :] - 1)))
        self.energy_error = float(np.max(np.abs(np.sum(interior * self.u, axis=-1) - self.energy[:, None])
                                         / np.maximum(1, abs(self.energy[:, None]))))
        if max(self.element_error, self.energy_error) > 1e-9:
            raise ValueError('The interpolated heat-release states violate conservation')


def fit_composition(states, degree):
    raw = states.species_training_data()
    return ridge(basis(states.inputs, degree), raw.reshape(len(raw), -1)).reshape(-1, *raw.shape[1:])


def set_composition(states, coefficients, degree):
    predicted = np.einsum('if,fjs->ijs', basis(states.inputs, degree), coefficients)
    states.set_composition(predicted)


def fit_clock(states, onset, degree, anchor):
    crossing = np.array([first_passage(ref, ref[0, 1] + TIMING_NODES[1:] * rise)
                         for ref, rise in zip(states.full_reference, states.rise)])
    times = np.column_stack((crossing[:, 0] - onset if anchor == 'after induction' else crossing[:, 0],
                             np.diff(crossing, axis=1)))
    if np.any(times <= 0):
        raise ValueError('The first heat-release landmark precedes the fixed induction time')
    return ridge(basis(states.inputs, degree), np.log(times))


def timeline(states, onset, coefficients, degree, anchor, anchor_shift=None):
    steps = np.exp(basis(states.inputs, degree) @ coefficients)
    if anchor == 'absolute time':
        if anchor_shift is not None:
            steps[:, 0] += anchor_shift
        steps[:, 0] = np.maximum(steps[:, 0] - onset, 1e-9)
    elif anchor_shift is not None:
        raise ValueError('An anchor shift requires a clock with an absolute first landmark')
    knots = onset[:, None] + np.column_stack((np.zeros_like(onset), np.cumsum(steps, axis=1)))
    last = TIMING_NODES[-1]
    central = states.grid <= last
    tail = states.grid[(states.grid > last) & (states.grid < 1)]
    rates = steps[:, -1] / np.log((1 - TIMING_NODES[-2]) / (1 - last))
    t = PchipInterpolator(TIMING_NODES, knots, axis=1)(states.grid[central])
    t_tail = knots[:, -1:] + rates[:, None] * np.log((1 - last) / (1 - tail))[None, :]
    return np.column_stack((t, t_tail, knots[:, -1] + rates * 18))


def validation_score(rows, states):
    thermal = np.array([r['front_same_time_mae_K'] for r in rows]) / states.rise
    water = [r['front_H2O_mae_peak_scaled'] for r in rows]
    return float((thermal.mean() + np.mean(water)) / 2)


def add_integrated_errors(rows, states, model_times):
    for i, row in enumerate(rows):
        start, end = states.target_times[i, [1, -1]]
        reference_time = states.reference[i][:, 0]
        model_time = model_times[i]
        time = np.union1d(reference_time, model_time)
        time = np.r_[start, time[(time > start) & (time < end)], end]
        for key, ref, model, scale in (
                ('time_weighted_front_T_mae_K', states.reference[i][:, 1], states.temperature[i], 1),
                ('time_weighted_front_H2O_mae_peak_scaled', states.reference[i][:, 5], states.concentrations[i, :, 2],
                 states.species_scales[i, 0, 1])):
            difference = np.interp(time, model_time, model) - np.interp(time, reference_time, ref)
            a, b = np.abs(difference[:-1]), np.abs(difference[1:])
            height = (a + b) / 2
            crossed = difference[:-1] * difference[1:] < 0
            height[crossed] = (a[crossed]**2 + b[crossed]**2) / (2 * (a[crossed] + b[crossed]))
            row[key] = float(np.diff(time) @ height / ((end - start) * scale))


def plot(output, test, predicted, baseline, baseline_times):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ordered = np.argsort(test.target_times[:, 0])
    indexes = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
    for i, (ax_temp, ax_water) in zip(indexes, axes.T):
        ref = test.reference[i]
        tmax = 1.6 * test.target_times[i, 0] * 1e6
        for ax, col, early, refined in ((ax_temp, 1, baseline.temperature[i], test.temperature[i]),
                                         (ax_water, 5, baseline.concentrations[i, :, 2], test.concentrations[i, :, 2])):
            ax.plot(ref[:, 0] * 1e6, ref[:, col], color='#141a24', lw=2, label='CHEMAR')
            for time, values, style, color, name in (
                    (baseline_times[i], early, '--', '#a74b30', 'До уточнения'),
                    (predicted[i], refined, '-', '#267094', 'Уточнённая модель')):
                x = np.r_[0., time[time * 1e6 < tmax] * 1e6, tmax]
                ax.plot(x, np.interp(x * 1e-6, time, values), ls=style, color=color, lw=1.6, label=name)
            ax.set_xlim(0, tmax)
            ax.grid(alpha=.17)
        ax_temp.set_title(f'Тестовый опыт {test.experiments[i]["experiment_id"]}')
        ax_water.set_xlabel('Время, мкс')
    axes[0, 0].set_ylabel('Температура, K')
    axes[1, 0].set_ylabel('H₂O, моль/м³')
    axes[0, 0].legend(frameon=False, loc='upper left', fontsize=9)
    fig.savefig(output / 'held_out_fronts.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--baseline', type=Path, default=Path('output/dataset_pilot_dissociation_fit/comparison.json'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_heat_release_fit'))
    args = parser.parse_args()
    thermo_path = args.source / 'snapshot/species.yaml'
    manifest_hash = sha256(args.source / 'manifest.json')
    thermo_hash = sha256(thermo_path)
    previous = read_json(args.baseline)
    if previous['pilot_manifest_sha256'] != manifest_hash or previous['species_sha256'] != thermo_hash:
        raise ValueError('Baseline and refined model must use the same pilot and thermodynamic input')
    thermo = EquilibriumThermo(load_yaml(thermo_path))
    cases = list(load_composition_cases(args.source, thermo))
    test_ids = [e['experiment_id'] for e, _ in cases if e['split'] == 'test']
    if test_ids != previous['test_ids']:
        raise ValueError('Test split differs from the previous study')
    grid = np.unique(np.r_[np.linspace(0, 1, 241), TIMING_NODES, .9995, .9999, .99999, .999999])
    train, validation = [FrontStates([case for case in cases if case[0]['split'] == split], thermo, grid)
                         for split in ('train', 'validation')]
    p = previous['models'][previous['selected_model']]['parameters']
    induction, heat = p['induction'], p['heat_release']
    log_i = np.log(induction['k_ref_s_inv'])
    slopes = np.array([induction['E_over_R_K'] / ENERGY_SCALE, induction['density_order'], induction['phi_order']])
    train_onset = np.exp(-log_i - train.inputs @ slopes)
    validation_onset = np.exp(-log_i - validation.inputs @ slopes)

    clocks = {(degree, anchor): fit_clock(train, train_onset, degree, anchor)
              for degree in (1, 2, 3) for anchor in ('after induction', 'absolute time')}
    compositions = {degree: fit_composition(train, degree) for degree in (1, 2)}
    candidates = []
    for composition_degree, composition in compositions.items():
        set_composition(validation, composition, composition_degree)
        validation.prepare_targets()
        for (clock_degree, anchor), clock in clocks.items():
            times = timeline(validation, validation_onset, clock, clock_degree, anchor)
            rows = list(score_at_times(validation, times, 'validation'))
            candidates.append(dict(composition_degree=composition_degree, clock_degree=clock_degree, anchor=anchor,
                                   validation_loss=validation_score(rows, validation), validation_metrics=summarize(rows)))
    selected = min(candidates, key=lambda x: x['validation_loss'])
    comp_degree, clock_degree, anchor = selected['composition_degree'], selected['clock_degree'], selected['anchor']
    print('Selected by validation:', comp_degree, clock_degree, anchor, selected['validation_loss'], flush=True)

    test_cases = [case for case in cases if case[0]['split'] == 'test']
    test = FrontStates(test_cases, thermo, grid)
    set_composition(test, compositions[comp_degree], comp_degree)
    test_onset = np.exp(-log_i - test.inputs @ slopes)
    test_times = timeline(test, test_onset, clocks[clock_degree, anchor], clock_degree, anchor)
    test.prepare_targets()
    previous_cases = [(e, ref[:, [0, 1, 2, *(3 + j for j in thermo.active_indices)]]) for e, ref in test_cases]
    baseline = EquilibriumBatch(previous_cases, thermo, 1401)
    previous_times = TwoStage(baseline).predict(np.r_[log_i, slopes, np.log(heat['k_ref']),
                                                     heat['beta'], heat['E_over_R_K'] / ENERGY_SCALE])
    old_rows = list(score_at_times(baseline, previous_times, 'equilibrium baseline'))
    new_rows = list(score_at_times(test, test_times, 'refined heat release'))
    add_integrated_errors(old_rows, baseline, previous_times)
    add_integrated_errors(new_rows, test, test_times)
    model_path = args.output / 'heat_release_model.npz'
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(model_path, grid=grid, temperature_knots=TIMING_NODES, induction_log_rate=log_i,
                        induction_slopes=slopes, clock=clocks[clock_degree, anchor], composition=compositions[comp_degree])
    with (args.output / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(old_rows[0]))
        writer.writeheader()
        writer.writerows(old_rows + new_rows)
    metrics = ('front_same_time_mae_K', 'front_H2O_mae_peak_scaled', 'ignition_rel_error', 'final_T_error_K')
    integrated = ('time_weighted_front_T_mae_K', 'time_weighted_front_H2O_mae_peak_scaled')
    atomic_json(args.output / 'comparison.json', dict(
        pilot_manifest_sha256=manifest_hash, species_sha256=thermo_hash,
        baseline_sha256=sha256(args.baseline), model_sha256=sha256(model_path),
        test_ids=test_ids, state_coordinate='(T-T0)/(T_UV-T0)', induction='fixed from previous fit',
        projection='minimum relative entropy with H, O and internal energy held fixed',
        validation_loss='mean of front T MAE / equilibrium T rise and front H2O MAE / reference peak',
        candidates=candidates, selected=selected, baseline_test=summarize(old_rows), refined_test=summarize(new_rows),
        paired_improvements={key: sum(abs(new[key]) < abs(old[key]) for old, new in zip(old_rows, new_rows)) for key in metrics},
        time_weighted_test_medians={key: dict(baseline=float(np.median([row[key] for row in old_rows])),
                                              refined=float(np.median([row[key] for row in new_rows])),
                                              improved_cases=sum(new[key] < old[key] for old, new in zip(old_rows, new_rows)))
                                    for key in integrated},
        max_terminal_grid_time_s=float(test_times[:, -1].max()),
        max_relative_element_error=test.element_error, max_relative_energy_error=test.energy_error))
    plot(args.output, test, test_times, baseline, previous_times)


if __name__ == '__main__':
    main()
