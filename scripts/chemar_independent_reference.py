"""Create a frozen-baseline Sobol holdout and run its CHEMAR reference trajectories."""

import argparse
import copy
import csv
from itertools import product
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chemar_dataset.config import PARAMETERS, composition, load_config
from chemar_dataset.pipeline import generate, read_plan
from chemar_dataset.storage import atomic_json, read_json, sha256


BASELINE_PATH = Path('models/chemar_baseline_v1.json')
SEED = 20261217
N_SOBOL = 100
REFERENCE_SETTINGS = dict(relative_tolerance=1e-8, absolute_tolerance_mol_m3=1e-13,
                          nonlinear_tolerance=1e-3, max_step_s=1e-6)
DUPLICATE_TOLERANCE = 1e-8  # L-infinity in the normalized initial-condition box.
BENCHMARK_IDS = [0, 14, 28, 42, 57, 71, 85, 99]


def frozen_paths():
    pin = read_json(BASELINE_PATH)
    bundle = BASELINE_PATH.parent / pin['bundle']
    paths = dict(registry=bundle / 'coefficients.json', coefficients=bundle / 'heat_release_coefficients.npz',
                 initial=bundle / 'chemar/initial.yaml', species=bundle / 'chemar/species.yaml',
                 reactions=bundle / 'chemar/reactions.yaml', solver=Path('build-cpp17/chemar.exe'))
    keys = dict(registry='coefficient_registry_sha256', coefficients='tabulated_coefficients_sha256',
                initial='detailed_initial_sha256', species='detailed_species_sha256',
                reactions='detailed_reactions_sha256', solver='detailed_solver_sha256')
    for name, path in paths.items():
        if sha256(path) != pin[keys[name]]:
            raise ValueError(f'Frozen baseline checksum mismatch for {path}')
    return pin, paths


def read_existing(artifact_root, output):
    points, sources = [], []
    output = output.resolve()
    for path in sorted(artifact_root.glob('dataset*/**/plan.jsonl')):
        if path.resolve().is_relative_to(output):
            continue
        entries = list(read_plan(path.parent))
        points.extend([e['parameters'][key] for key in PARAMETERS] for e in entries)
        sources.append(dict(plan=path.as_posix(), sha256=sha256(path), records=len(entries)))
    if not points:
        raise ValueError('The existing pilot and calibration plans must be available for the overlap test')
    return np.unique(np.asarray(points, dtype=float), axis=0), sources


def discharge_design(existing, bounds):
    lo, hi = bounds.T
    span = hi - lo
    existing_tree = cKDTree((existing - lo) / span)
    sobol = qmc.Sobol(d=3, scramble=True, seed=SEED).random_base2(m=7)
    accepted, neighbors, dropped = [], [], []

    def add(point, group, kind, sobol_index=None):
        previous_distance = float(existing_tree.query(point, p=np.inf)[0])
        within_new = min((float(np.max(abs(point - q))) for q in neighbors), default=np.inf)
        if min(previous_distance, within_new) <= DUPLICATE_TOLERANCE:
            if group != 'sobol':
                raise ValueError(f'Boundary case {point} overlaps a previous design')
            dropped.append(sobol_index)
            return
        physical = (lo + span * point).tolist()
        accepted.append(dict(experiment_id=len(accepted), split='test', kind=kind, group=group,
                             sobol_index=sobol_index, parameters=dict(zip(PARAMETERS, physical)),
                             mole_fractions=composition(physical[2]), nearest_existing_linf=previous_distance))
        neighbors.append(point)

    for index, point in enumerate(sobol):
        add(point, 'sobol', 'sobol', index)
        if len(accepted) == N_SOBOL:
            break
    if len(accepted) != N_SOBOL:
        raise ValueError('The 128-point Sobol block does not supply 100 unique states')

    for codimension, kind in ((1, 'face_center'), (2, 'edge_midpoint')):
        for coordinates in product((0., .5, 1.), repeat=3):
            if sum(x != .5 for x in coordinates) == codimension:
                add(np.array(coordinates), 'boundary', kind)
    return accepted, dropped


def space_check(output, archived, count):
    reference = read_json(archived / 'summary.json')
    completed = reference['status_counts']['success']
    archived_bytes = reference['successful_csv_bytes'] + reference['parquet_bytes']
    estimated_bytes = int(np.ceil(archived_bytes * count / completed))
    reserve = 2 * estimated_bytes + 2 * 1024**3
    disk = shutil.disk_usage(output.resolve())
    result = dict(volume=output.resolve().anchor, free_bytes_before=disk.free, estimate_bytes=estimated_bytes,
                  budget_bytes=reserve, basis=str(archived), sample_count=completed,
                  settings=REFERENCE_SETTINGS)
    if disk.free < reserve:
        raise OSError(f'Free space {disk.free:,} bytes is below the projected budget {reserve:,} bytes')
    return result


def write_design_csv(path, cases):
    fields = ['experiment_id', 'group', 'kind', 'sobol_index', *PARAMETERS,
              'nearest_existing_linf', 'benchmark']
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({**{key: case.get(key) for key in fields}, **case['parameters'],
                             'benchmark': case['experiment_id'] in BENCHMARK_IDS})


def run_group(root, config, cases, workers):
    cfg = copy.deepcopy(config)
    cfg.update(include_control=False, explicit_design=cases)
    cfg['execution'].update(workers=workers, timeout_s=180)
    summary, code = generate(root, cfg, len(cases), resume=(root / 'manifest.json').exists(), retry_failed=True)
    if code or summary['status_counts'].get('success') != len(cases) or summary['export_failures']:
        raise RuntimeError(f'Incomplete reference campaign in {root}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output/dataset_chemar_independent_v1'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    pin, paths = frozen_paths()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path('configs/dataset_pilot.yaml'))
    bounds = np.array([cfg['sampling']['ranges'][key]['bounds'] for key in PARAMETERS])
    cfg.update(initial_yaml=str(paths['initial'].resolve()), species_yaml=str(paths['species'].resolve()),
               reactions_yaml=str(paths['reactions'].resolve()), solver_executable=str(paths['solver'].resolve()), seed=SEED,
               simulation=dict(time_end_s=1e-3, solver=REFERENCE_SETTINGS), validation={})

    plan_file = root / 'independent_design.json'
    if plan_file.exists():
        design = read_json(plan_file)
        if design['baseline_manifest_sha256'] != sha256(BASELINE_PATH):
            raise ValueError('Cannot continue a design created with a different baseline')
        for source in design['overlap_sources']:
            if sha256(Path(source['plan'])) != source['sha256']:
                raise ValueError(f"The prior overlap catalogue changed: {source['plan']}")
        cases = design['cases']
    else:
        existing, sources = read_existing(Path('output'), root)
        cases, skipped = discharge_design(existing, bounds)
        disk = space_check(root, Path('output/dataset_pilot_boundary_convergence/rtol_1e-08'), len(cases))
        design = dict(baseline=pin['model_id'], baseline_manifest_sha256=sha256(BASELINE_PATH), seed=SEED,
                      scipy_version=scipy.__version__, sobol_block=128, sobol_scrambled=True,
                      sobol_count=N_SOBOL, boundary_count=len(cases)-N_SOBOL, skipped_sobol_indices=skipped,
                      parameter_order=list(PARAMETERS), parameter_bounds=bounds.tolist(),
                      duplicate_tolerance_normalized=DUPLICATE_TOLERANCE, prior_unique_states=len(existing),
                      overlap_sources=sources, benchmark_ids=BENCHMARK_IDS, disk_preflight=disk,
                      minimum_distance_to_prior_normalized=min(case['nearest_existing_linf'] for case in cases),
                      cases=cases)
        atomic_json(plan_file, design)
        write_design_csv(root / 'independent_design.csv', cases)
        print(f"Disk before generation: {disk['free_bytes_before'] / 1e9:.1f} GB free; "
              f"reference forecast {disk['estimate_bytes'] / 1e9:.1f} GB, budget {disk['budget_bytes'] / 1e9:.1f} GB", flush=True)
        print(f"{len(cases)} disjoint states, {len(existing)} unique archived states checked", flush=True)

    # Time the serial subgroup without any competing detailed-solver workers.
    benchmark = [case for case in cases if case['experiment_id'] in BENCHMARK_IDS]
    remaining = [case for case in cases if case['experiment_id'] not in BENCHMARK_IDS]
    serial = run_group(root / 'reference_serial', cfg, benchmark, 1)
    bulk = run_group(root / 'reference_parallel', cfg, remaining, args.workers)
    atomic_json(root / 'reference_results.json', dict(settings=REFERENCE_SETTINGS, serial=serial, parallel=bulk,
                                                      free_bytes_after=shutil.disk_usage(root).free))


if __name__ == '__main__':
    main()
