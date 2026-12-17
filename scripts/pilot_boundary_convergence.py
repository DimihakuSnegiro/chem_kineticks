"""Compare the existing CHEMAR solver at the eight pilot-domain corners."""

import argparse
import copy
import csv
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chemar_dataset.analysis import compare_trajectories, records, trajectory_path, values
from chemar_dataset.config import PARAMETERS, composition, load_config, load_yaml
from chemar_dataset.pipeline import generate
from chemar_dataset.storage import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/dataset_pilot.yaml'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_boundary_convergence'))
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ranges = cfg['sampling']['ranges']
    design = []
    for index, corner in enumerate(product(*(ranges[key]['bounds'] for key in PARAMETERS))):
        design.append(dict(experiment_id=index, split='control', kind='pilot_corner',
                           parameters=dict(zip(PARAMETERS, corner)), mole_fractions=composition(corner[2])))
    cfg.update(include_control=False, explicit_design=design)
    cfg['execution']['workers'] = args.workers
    names = [s['name'] for s in load_yaml(Path(cfg['species_yaml']))['species']]
    levels = [(1e-8, 1e-13), (1e-9, 1e-14)]
    summaries, curves = [], []
    for rtol, atol in levels:
        campaign = copy.deepcopy(cfg)
        campaign['simulation']['solver'].update(relative_tolerance=rtol,
                                               absolute_tolerance_mol_m3=atol,
                                               nonlinear_tolerance=1e-3, max_step_s=1e-6)
        root = args.output / f'rtol_{rtol:g}'
        summary, code = generate(root, campaign, len(design), resume=(root / 'manifest.json').exists(),
                                 retry_failed=True)
        summaries.append(dict(rtol=rtol, atol_mol_m3=atol, exit_code=code, summary=summary))
        atomic_json(args.output / 'runs.json', summaries)
        curves.append({experiment['experiment_id']: trajectory_path(root, experiment)
                       for experiment, meta in records(root)
                       if meta.get('status') == 'success' and trajectory_path(root, experiment).is_file()})

    limits = cfg['validation']
    results = []
    for experiment in design:
        index = experiment['experiment_id']
        result = dict(experiment_id=index, **experiment['parameters'])
        if all(index in level for level in curves):
            result.update(compare_trajectories(values(curves[0][index]), values(curves[1][index]), names))
            ignition_error = result['ignition_relative_error']
            result['status'] = 'within_pairwise_limits' if (
                result['max_temperature_error_K'] <= limits['max_temperature_error_K']
                and result['max_concentration_peak_scaled_error'] <= limits['max_concentration_scaled_error']
                and ignition_error is not None and ignition_error <= limits['max_ignition_relative_error']
            ) else 'thresholds_exceeded'
        else:
            result['status'] = 'incomplete'
        results.append(result)
    atomic_json(args.output / 'comparison.json', dict(
        horizon_s=cfg['simulation']['time_end_s'], levels=summaries, nonlinear_tolerance=1e-3,
        max_step_s=1e-6, limits={key: limits[key] for key in (
            'max_temperature_error_K', 'max_concentration_scaled_error', 'max_ignition_relative_error')},
        results=results))
    columns = ['experiment_id', *PARAMETERS, 'status', 'max_temperature_error_K',
               'max_concentration_peak_scaled_error', 'ignition_relative_error', 'ignition_shift_s',
               'worst_temperature_time_s', 'final_temperature_difference_K']
    with (args.output / 'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    return int(any(row['status'] == 'incomplete' for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
