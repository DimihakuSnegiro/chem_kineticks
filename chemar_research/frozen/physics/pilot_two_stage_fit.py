"""Fit an induction clock followed by the pilot's reversible global reaction."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from pilot_arrhenius_fit import (Batch, ENERGY_SCALE, R, REFERENCE_TEMPERATURE,
                                load_cases, load_yaml, score_at_times, summarize)
from chemar_dataset.storage import atomic_json, read_json, sha256


REFERENCE_DENSITY = 0.18  # kg/m³
MODEL_LABEL = 'induction + heat release'


class TwoStage:
    def __init__(self, batch):
        self.batch = batch
        self.induction_design = np.array([
            [1.0, -ENERGY_SCALE * (1 / p['temperature_K'] - 1 / REFERENCE_TEMPERATURE),
             np.log(p['density_kg_m3'] / REFERENCE_DENSITY), np.log(p['equivalence_ratio'])]
            for p in (experiment['parameters'] for experiment in batch.experiments)
        ])

    def induction(self, parameters):
        return np.exp(-self.induction_design @ parameters[:4])

    def predict(self, parameters):
        return self.induction(parameters)[:, None] + self.batch.predict(parameters[4:])

    def timing_residuals(self, parameters):
        return self.batch.timing_residuals_at_landmarks(self.batch.landmarks(self.predict(parameters)))


def optimize(training, fit_beta):
    batch = training.batch
    lower = np.array([0, 0, -5, -8, 0, -10, 0])
    upper = np.array([25, 8, 5, 8, 32, 10, 5])
    free = np.arange(len(lower)) if fit_beta else np.array([0, 1, 2, 3, 4, 6])

    def expand(p):
        parameters = np.zeros(len(lower))
        parameters[free] = p
        return parameters

    def residuals(p):
        return batch.residuals_at_times(training.predict(expand(p)))

    trials = [(0, .05), (0, .7), (0, 1.6), (0, 3.2)]
    if fit_beta:
        trials += [(-6, .4), (6, .4), (-6, 1.6), (6, 1.6)]
    candidates = []
    search_options = dict(bounds=(lower[free], upper[free]), x_scale='jac', diff_step=1e-5)
    for beta, heat_energy in trials:
        landmarks = batch.landmarks(batch.predict([0, beta, heat_energy]))
        duration = landmarks[:, -1] - landmarks[:, 1]
        heat_rate = float(np.clip(np.mean(np.log(duration / batch.target_duration)), .1, 31.9))
        delay = np.maximum(batch.target_times[:, 0] - landmarks[:, 0] * np.exp(-heat_rate),
                           .02 * batch.target_times[:, 0])
        induction = np.linalg.lstsq(training.induction_design, -np.log(delay), rcond=None)[0]
        start = np.clip(np.r_[induction, heat_rate, beta, heat_energy], lower + .001, upper - .001)
        # Use the smooth temperature timing terms to initialize the fit before adding species errors.
        timing = least_squares(lambda p: training.timing_residuals(expand(p)), start[free],
                               max_nfev=45, ftol=1e-8, **search_options)
        candidates.append(least_squares(residuals, timing.x, max_nfev=140, ftol=1e-9, **search_options))
    best = min(candidates, key=lambda result: result.cost)
    if not best.success:
        best = least_squares(residuals, best.x, max_nfev=350, ftol=1e-9, **search_options)
    if not best.success:
        raise RuntimeError(f'Two-stage fit did not converge: {best.message}')

    parameters = expand(best.x)
    ind_logk, ind_energy, density_order, phi_order, heat_logk, beta, heat_energy = parameters
    induction_er = ind_energy * ENERGY_SCALE
    heat_er = heat_energy * ENERGY_SCALE
    induction = dict(k_ref_s_inv=float(np.exp(ind_logk)), tau_ref_s=float(np.exp(-ind_logk)),
                     A_s_inv=float(np.exp(ind_logk + induction_er / REFERENCE_TEMPERATURE)),
                     E_over_R_K=induction_er, Ea_kJ_mol=induction_er * R / 1000,
                     density_order=density_order, phi_order=phi_order)
    heat_release = dict(k_ref=float(np.exp(heat_logk)), beta=beta,
                        A=float(np.exp(heat_logk - beta * np.log(REFERENCE_TEMPERATURE)
                                       + heat_er / REFERENCE_TEMPERATURE)),
                        E_over_R_K=heat_er, Ea_kJ_mol=heat_er * R / 1000)
    names = np.array(['ln_k_ind', 'E_ind/(10000 R)', 'density_order', 'phi_order', 'ln_k_heat',
                      'beta_heat', 'E_heat/(10000 R)'])
    at_bound = np.minimum(parameters[free] - lower[free], upper[free] - parameters[free]) < 1e-5
    return parameters, dict(induction=induction, heat_release=heat_release, cost=float(best.cost),
                            active_bounds=names[free][at_bound].tolist(),
                            bounds={name: [int(lower[i]), int(upper[i])] for i, name in enumerate(names) if i in free},
                            starts=[dict(cost=float(s.cost), success=bool(s.success), evaluations=s.nfev)
                                    for s in candidates])


def comparison_plot(output, batch, timelines, selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    test = sorted([i for i, e in enumerate(batch.experiments) if e['split'] == 'test'],
                  key=lambda i: batch.target_times[i, 0])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
    for i, (temperature, water) in zip((test[0], test[len(test) // 2], test[-1]), axes.T):
        ref = batch.reference[i]
        t_max = 1.65 * batch.target_times[i, 0] * 1e6
        for ax, measured, state in ((temperature, 1, batch.temperature[i]), (water, 5, batch.concentrations[i, :, 2])):
            ax.plot(ref[:, 0] * 1e6, ref[:, measured], color='#141a24', lw=2, label='CHEMAR')
            for label, name, color, style in (('beta fixed at zero', 'Одна стадия, β=0', '#a74b30', '--'),
                                              (selected, 'Две стадии', '#267094', '-')):
                timeline = timelines[label][i] * 1e6
                grid = np.r_[0., timeline[(timeline > 0) & (timeline < t_max)], t_max]
                ax.plot(grid, np.interp(grid, timeline, state), label=name, color=color, ls=style, lw=1.8)
            ax.set_xlim(0, t_max)
            ax.grid(alpha=.17)
        temperature.set_title(f'Тестовый опыт {batch.experiments[i]["experiment_id"]}')
        water.set_xlabel('Время, мкс')
    axes[0, 0].set_ylabel('Температура, K')
    axes[1, 0].set_ylabel('H₂O, моль/м³')
    axes[0, 0].legend(frameon=False, loc='upper left', fontsize=9)
    fig.savefig(output / 'held_out_profiles.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--baseline', type=Path, default=Path('output/dataset_pilot_arrhenius_fit/fit.json'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_two_stage_fit'))
    args = parser.parse_args()
    cases = list(load_cases(args.source))
    thermo_path = args.source / 'snapshot/species.yaml'
    manifest_hash = sha256(args.source / 'manifest.json')
    thermo_hash = sha256(thermo_path)
    baseline = read_json(args.baseline)
    if baseline['reference_manifest_sha256'] != manifest_hash or baseline['species_sha256'] != thermo_hash:
        raise ValueError('The single-stage comparison must use the same pilot and thermodynamic data')
    thermo = load_yaml(thermo_path)
    train = TwoStage(Batch([case for case in cases if case[0]['split'] == 'train'], thermo, 1401))
    validation = TwoStage(Batch([case for case in cases if case[0]['split'] == 'validation'], thermo, 1401))
    pilot = TwoStage(Batch(cases, thermo, 1401))
    dense = TwoStage(Batch(cases, thermo, 2801))
    models, timelines, selected_parameters = {}, {}, {}

    for label, model in baseline['models'].items():
        p = model['parameters']
        timelines[label] = pilot.batch.predict([np.log(p['k_ref']), p['beta'], p['E_over_R_K'] / ENERGY_SCALE])
        models[label] = dict(stages=1, parameters=p)
    for label, fit_beta in ((f'{MODEL_LABEL}, beta fixed at zero', False), (f'{MODEL_LABEL}, beta fitted', True)):
        parameters, result = optimize(train, fit_beta)
        selected_parameters[label] = parameters
        timelines[label] = pilot.predict(parameters)
        coarse = pilot.batch.landmarks(timelines[label])
        refined = dense.batch.landmarks(dense.predict(parameters))
        residuals = validation.batch.residuals_at_times(validation.predict(parameters))
        models[label] = dict(stages=2, parameters=result,
                             validation_objective_per_experiment=float(residuals @ residuals / len(validation.batch.experiments)),
                             max_quadrature_refinement_relative_change=float(np.max(np.abs(coarse / refined - 1))))
        print(label, result['induction'], result['heat_release'], flush=True)

    selected = min(selected_parameters, key=lambda label: models[label]['validation_objective_per_experiment'])
    rows = []
    for label, timeline in timelines.items():
        scores = list(score_at_times(pilot.batch, timeline, label))
        for row, times in zip(scores, timeline):
            row['induction_duration_s'] = float(times[0])
        models[label]['split_metrics'] = {split: summarize([row for row in scores if row['split'] == split])
                                          for split in ('train', 'validation', 'test', 'control')}
        rows.extend(scores)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(args.output / 'comparison.json', dict(
        pilot_manifest_sha256=manifest_hash, pilot_species_sha256=thermo_hash,
        baseline_fit_sha256=sha256(args.baseline), reference_temperature_K=REFERENCE_TEMPERATURE,
        reference_density_kg_m3=REFERENCE_DENSITY, reference_equivalence_ratio=1.0,
        induction_rate='k_ref*exp[-(E_ind/R)*(1/T0-1/T_ref)]*(rho0/rho_ref)^m*phi^n',
        induction_stage='Normalized clock from 0 to 1, with composition and temperature held at their initial state',
        heat_release_stage=baseline['rate'], heat_rate_units=baseline['k_ref_units'],
        heat_pre_exponential_units=baseline['pre_exponential_units'], fit_targets=baseline['fit_targets'],
        selected_two_stage=selected, holdout_experiment_ids=[e['experiment_id'] for e in pilot.batch.experiments
                                                            if e['split'] == 'test'], models=models))
    comparison_plot(args.output, pilot.batch, timelines, selected)
    print('Selected on validation:', selected, flush=True)


if __name__ == '__main__':
    main()
