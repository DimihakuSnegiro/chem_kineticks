"""Factorial UV-equilibrium study of OH, H and O in the CHEMAR species set."""

from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np

from chemar_independent_evaluate import FrozenSurrogate, write_csv
from chemar_independent_reference import frozen_paths
from chemar_learning_study import initial_sample
from chemar_precision_study import read_references
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from pilot_arrhenius_fit import R
from pilot_dissociation_fit import EquilibriumThermo


SOURCE = Path('output/dataset_chemar_precision_v1')
OUTPUT = Path('output/dataset_chemar_radical_phase_v1')
BASE = ('H2', 'O2', 'H2O')
RADICALS = ('OH', 'H', 'O')
SUBSETS = [frozenset(part) for count in range(4) for part in combinations(RADICALS, count)]


def label(part):
    return '+'.join(name for name in RADICALS if name in part) or 'base'


def equilibrium(cases, model, species, names):
    by_name = {entry['name']:entry for entry in species}
    thermo = EquilibriumThermo({'species':[by_name[name] for name in names]})
    native = np.vstack([initial_sample(model, case) for case in cases])
    t0 = native[:, 1]
    c0 = native[:, [3 + model.thermo.names.index(name) for name in names]]
    atoms = c0 @ thermo.atoms
    energy = np.sum(c0 * thermo.energies(t0)[0], axis=1)
    temperature, c = thermo.uv(t0, atoms, energy)
    u, _ = thermo.energies(temperature)
    masses = np.array([by_name[name]['molar_mass_kg_mol'] for name in names])
    energy_error = np.abs(np.sum(c * u, axis=1) - energy) / np.maximum(1., abs(energy))
    atom_error = np.max(abs(c @ thermo.atoms / atoms - 1), axis=1)
    mass_error = abs((c @ masses) / (c0 @ masses) - 1)
    if max(energy_error.max(), atom_error.max(), mass_error.max()) > 1e-9 or np.any(c < 0):
        raise ValueError(f'Invalid UV equilibrium for {names}')
    values = dict(T_K=temperature, P_Pa=R * temperature * c.sum(axis=1), energy_rel=energy_error,
                  atom_rel=atom_error, mass_rel=mass_error)
    values.update({name:c[:, names.index(name)] if name in names else np.zeros(len(cases))
                   for name in model.thermo.names})
    return values


def shapley(results, name, field):
    values = []
    for subset in SUBSETS:
        if name not in subset:
            k = len(subset)
            values.append(factorial(k) * factorial(2 - k) / 6 *
                          (results[subset][field] - results[subset | {name}][field]))
    return np.sum(values, axis=0)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _, paths = frozen_paths()
    species = load_yaml(paths['species'])['species']
    plan = read_json(SOURCE / 'plan.json')
    cases = plan['reference']
    model = FrozenSurrogate()
    subsets = {part:equilibrium(cases, model, species, [*BASE, *(name for name in RADICALS if name in part)])
               for part in SUBSETS}
    results = {label(part):data for part, data in subsets.items()}
    results['full8'] = equilibrium(cases, model, species, model.thermo.names)
    terminal = np.stack([raw[-1] for raw in read_references(SOURCE, cases)])
    full = results['full8']
    if np.max(abs(full['T_K'] - terminal[:, 1])) > 1e-6:
        raise ValueError('The full equilibrium does not reproduce terminal CHEMAR')
    ship = shapley(subsets, 'OH', 'T_K') + shapley(subsets, 'H', 'T_K') + shapley(subsets, 'O', 'T_K')
    if not np.allclose(ship, results['base']['T_K'] - results['OH+H+O']['T_K'], atol=1e-9, rtol=0):
        raise ValueError('The factorial temperature contributions must sum to total cooling')
    metrics, cases_out, attribution, contributions = [], [], [], []
    for i, (case, ref) in enumerate(zip(cases, terminal)):
        known = dict(zip(('T_K', 'P_Pa', *model.thermo.names), ref[1:]))
        for name, data in results.items():
            entry = {field:float(values[i]) for field, values in data.items()}
            errors = {f'{field}_error':entry[field] - known[field] for field in known}
            cases_out.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], subset=name,
                                  **case['parameters'], **entry, **errors))
    for subset, data in results.items():
        for group in ('all', 'sobol', 'boundary'):
            pick = np.array([group in ('all', case['cohort']) for case in cases])
            error = (data['T_K'] - terminal[:, 1])[pick]
            water = (data['H2O'] - terminal[:, 3 + model.thermo.names.index('H2O')])[pick]
            drop = (results['base']['T_K'] - data['T_K'])[pick]
            metrics.append(dict(subset=subset, cohort=group, n=len(error), T_bias_K=float(error.mean()),
                                T_mae_K=float(abs(error).mean()), T_rmse_K=float(np.sqrt((error**2).mean())),
                                T_p95_ae_K=float(np.percentile(abs(error), 95)), T_max_ae_K=float(abs(error).max()),
                                T_drop_mean_K=float(drop.mean()), H2O_bias_mol_m3=float(water.mean()),
                                H2O_mae_mol_m3=float(abs(water).mean())))
    for name in RADICALS:
        delta_t = shapley(subsets, name, 'T_K')
        delta_water = -shapley(subsets, name, 'H2O')
        added_alone = results['base']['T_K'] - results[name]['T_K']
        residual = results[label(set(RADICALS) - {name})]['T_K'] - results['OH+H+O']['T_K']
        attribution.append(dict(radical=name, alone_mean_K=float(added_alone.mean()),
                                add_last_mean_K=float(residual.mean()), shapley_mean_K=float(delta_t.mean()),
                                shapley_min_K=float(delta_t.min()), shapley_max_K=float(delta_t.max()),
                                shapley_H2O_mean_mol_m3=float(delta_water.mean())))
        contributions.extend(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], radical=name,
                                  shapley_K=float(delta_t[i]), shapley_H2O_mol_m3=float(delta_water[i]),
                                  alone_K=float(added_alone[i]), add_last_K=float(residual[i]))
                             for i, case in enumerate(cases))
    write_csv(OUTPUT / 'equilibrium_cases.csv', cases_out)
    write_csv(OUTPUT / 'equilibrium_summary.csv', metrics)
    write_csv(OUTPUT / 'radical_contributions.csv', attribution)
    write_csv(OUTPUT / 'radical_contribution_cases.csv', contributions)
    atomic_json(OUTPUT / 'equilibrium_protocol.json', dict(thermo_sha256=sha256(paths['species']),
                plan_sha256=sha256(SOURCE / 'plan.json'), cases=len(cases), base=BASE, radicals=RADICALS))


if __name__ == '__main__':
    main()
