"""CHEMAR calibration grid for the cold, dense, rich edge of the pilot domain."""

import argparse
import copy
from itertools import product
from pathlib import Path

import numpy as np

from pilot_dissociation_fit import EquilibriumThermo
from pilot_heat_release_fit import first_passage, load_composition_cases
from chemar_dataset.config import PARAMETERS, composition, load_config, load_yaml
from chemar_dataset.pipeline import generate, read_plan
from chemar_dataset.storage import atomic_json


# The archived corner audit isolates the (low T, high density, high phi) corner.
# Take the first eighth along T and phi, and the first quarter along density, measured from it.
CORE = ((0., .125), (.75, 1.), (.875, 1.))
ANCHOR = .03


def study_axes(ranges):
    lower, upper = np.array([ranges[name]['bounds'] for name in PARAMETERS]).T
    core = lower[:, None] + (upper - lower)[:, None] * np.array(CORE)
    return core, [np.linspace(*axis, 3) for axis in core]


def design(axes, kind, start=0):
    points = product(*(axis.tolist() for axis in axes))
    return [dict(experiment_id=i, split='control', kind=kind, parameters=dict(zip(PARAMETERS, point)),
                 mole_fractions=composition(point[2])) for i, point in enumerate(points, start)]


def run(cfg, output, experiments):
    campaign = copy.deepcopy(cfg)
    campaign.update(include_control=False, explicit_design=experiments)
    summary, code = generate(output, campaign, len(experiments), resume=(output / 'manifest.json').exists(),
                             retry_failed=True)
    if code or summary['status_counts'].get('success', 0) != len(experiments):
        raise RuntimeError(f'Incomplete CHEMAR campaign at {output}')
    return summary


def anchors(root, thermo):
    rows = []
    for exp, ref in load_composition_cases(root, thermo):
        temperature = ref[:1, 1]
        initial = ref[:1, 3:]
        u, _ = thermo.energies(temperature)
        equilibrium, _ = thermo.uv(temperature, initial @ thermo.atoms, np.sum(initial * u, axis=-1))
        target = temperature + ANCHOR * (equilibrium - temperature)
        rows.append(dict(experiment_id=exp['experiment_id'], **exp['parameters'],
                         t_03_s=float(first_passage(ref, target)[0]), equilibrium_K=float(equilibrium[0])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_edge_study'))
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(Path('configs/dataset_pilot.yaml'))
    cfg['execution']['workers'] = args.workers
    core, axes = study_axes(cfg['sampling']['ranges'])
    centers = [(axis[:-1] + axis[1:]) / 2 for axis in axes]
    thermo = EquilibriumThermo(load_yaml(Path(cfg['species_yaml'])))
    sets = [('grid', design(axes, 'edge_calibration')), ('centers', design(centers, 'edge_validation', 27))]
    pilot_experiment = next(e for e in read_plan(args.source) if e['experiment_id'] == 51)
    if any(exp['parameters'] == pilot_experiment['parameters'] for _, points in sets for exp in points):
        raise ValueError('Pilot test 51 must be excluded from edge calibration data')
    report = dict(anchor_progress=ANCHOR, axes=[axis.tolist() for axis in axes], core_bounds=core.tolist(), campaigns={})
    for name, experiments in sets:
        path = args.output / name
        report['campaigns'][name] = dict(summary=run(cfg, path, experiments), anchors=anchors(path, thermo))
        atomic_json(args.output / 'anchors.json', report)

    # The same input as 51 is rerun only to measure the dependence on C++ tolerances.
    # Its trajectory and timing are never passed to the calibration interpolator.
    strict = copy.deepcopy(cfg)
    strict['execution']['workers'] = 1
    strict['simulation']['solver'].update(relative_tolerance=1e-8, absolute_tolerance_mol_m3=1e-13,
                                          nonlinear_tolerance=1e-3, max_step_s=1e-6)
    path = args.output / 'diagnostic_51'
    report['diagnostic_51'] = dict(summary=run(strict, path, [pilot_experiment]), anchors=anchors(path, thermo))
    atomic_json(args.output / 'anchors.json', report)


if __name__ == '__main__':
    main()
