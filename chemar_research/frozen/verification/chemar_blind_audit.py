"""Freeze ML-M2.1, register a new test, run CHEMAR, and score without fitting."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256 as digest
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import qmc

from chemar_m21_inverse import load_inputs, make_reference, score, endpoint, timing_marks, SPECIES
from chemar_m21_study import phase_features, predict_phase
from chemar_ml_study import model_clock
from chemar_phase_resample import adaptive_temperature_clock, resample_phase_temperature
from chemar_critical_audit import audit_states, LIMITS
from chemar_independent_reference import BASELINE_PATH, DUPLICATE_TOLERANCE, frozen_paths, read_existing
from chemar_independent_evaluate import write_csv, interpolate
from chemar_precision_data import ROOT, execute, settings, state
from chemar_research_data import DATABASE, packed
from chemar_dataset.config import PARAMETERS, composition
from chemar_dataset.storage import atomic_json, read_json, sha256


OUTPUT = Path('output/dataset_chemar_blind_v1')
BOUNDS = np.array([[1000., 1200.], [.15, .21], [.8, 1.2]])
SEED = 20270123
BOUNDARY_SEED = 20270124
COUNTS = dict(sobol=32, boundary_face=6, boundary_edge=12)
CONTROLS = (0, 16, 32, 49)
METRICS = ('front_T_K_mae', 'front_H2_mae', 'front_O2_mae', 'front_H2O_mae', 'front_H_mae', 'front_O_mae',
           'front_OH_mae', 'front_pressure_Pa_mae', 't03_error_pct', 'ignition_error_pct', 'front_width_error_pct',
           't03_error_ns', 'ignition_error_ns', 'terminal_T_K_error', 'terminal_H2O_error', 'equilibrium_T_K_error')


def time_utc():
    return datetime.now(timezone.utc).isoformat()


def frozen_members(phase_path, data_path):
    _, paths = frozen_paths()
    names = ('chemar_blind_audit', 'chemar_ml_study', 'chemar_m21', 'chemar_m2', 'chemar_m21_study',
             'chemar_m21_two_stage', 'chemar_m21_inverse', 'chemar_m21_kinetics', 'chemar_phase_resample',
             'chemar_critical_audit', 'chemar_research_data', 'chemar_learning_data', 'chemar_precision_data',
             'chemar_global_reaction', 'chemar_independent_evaluate', 'chemar_independent_reference',
             'chemar_learning_study', 'pilot_heat_release_fit', 'pilot_dissociation_fit', 'pilot_arrhenius_fit')
    return [BASELINE_PATH, phase_path, data_path, ROOT / 'plan.json', *paths.values(),
            *[Path('scripts', f'{name}.py') for name in names], *sorted(Path('chemar_dataset').glob('*.py'))]


def historic_inputs():
    earlier, provenance = read_existing(Path('output'), OUTPUT)
    plans = [ROOT / 'plan.json', Path('output/dataset_chemar_learning_v1/plan.json'),
             Path('output/dataset_chemar_independent_v1/independent_design.json')]
    precision, learning, holdout = [read_json(path) for path in plans]
    groups = [*precision['training'].values(), precision['reference'], precision['cadence_checks'],
              learning['cases'], holdout['cases']]
    provenance += [dict(plan=path.as_posix(), sha256=sha256(path)) for path in plans]
    return np.unique(np.vstack([earlier, *[np.array(list(map(state, rows))) for rows in groups]]), axis=0), provenance


def build_design():
    old, provenance = historic_inputs()
    lower, upper = BOUNDS.T
    span = upper - lower
    tree = cKDTree((old - lower) / span)
    # The first complete, nonoverlapping base-two block is selected by coordinates only.
    for seed in range(SEED, SEED + 16):
        interior = qmc.Sobol(3, scramble=True, seed=seed).random_base2(5)
        if np.all(tree.query(interior, p=np.inf)[0] > DUPLICATE_TOLERANCE):
            break
    else:
        raise ValueError('Could not find a complete disjoint Sobol block')
    free_faces = .12 + .76 * qmc.Sobol(2, scramble=True, seed=BOUNDARY_SEED).random_base2(3)[:6]
    free_edges = .12 + .76 * qmc.Sobol(1, scramble=True, seed=BOUNDARY_SEED + 1).random_base2(4)[:12, 0]
    points = [(p, 'sobol', None, None) for p in interior]
    for (axis, wall), free in zip(product(range(3), (0., 1.)), free_faces):
        point = np.empty(3)
        point[axis] = wall
        point[np.arange(3) != axis] = free
        points.append((point, 'boundary_face', int(axis), wall))
    for (axis, wall_a, wall_b), free in zip(product(range(3), (0., 1.), (0., 1.)), free_edges):
        point = np.empty(3)
        point[axis] = free
        point[np.arange(3) != axis] = [wall_a, wall_b]
        points.append((point, 'boundary_edge', int(axis), [wall_a, wall_b]))
    coordinates = np.array([p for p, _, _, _ in points])
    new_distances = cKDTree(coordinates).query(coordinates, k=2, p=np.inf)[0][:, 1]
    prior_distances = tree.query(coordinates, p=np.inf)[0]
    if min(new_distances.min(), prior_distances.min()) <= DUPLICATE_TOLERANCE:
        raise ValueError('The frozen blind design overlaps an earlier or current point')
    tolerance, stride = settings('D4')
    cases = []
    for i, (point, kind, axis, wall) in enumerate(points):
        physical = (lower + span * point).tolist()
        cases.append(dict(experiment_id=i, group='blind', split='test', cohort='sobol' if kind == 'sobol' else 'boundary',
                          kind=kind, normalized=point.tolist(), axis=axis, wall=wall,
                          parameters=dict(zip(PARAMETERS, physical)), mole_fractions=composition(physical[2]),
                          nearest_previous_linf=float(prior_distances[i]), nearest_new_linf=float(new_distances[i]),
                          solver_overrides=tolerance, save_every=stride, retain_front=True, retain_full=False, benchmark=False))
    return dict(cases=cases, prior_states=len(old), comparison_sources=provenance, counts=COUNTS, bounds=BOUNDS.tolist(),
                sobol_seed=seed, boundary_seed=BOUNDARY_SEED, duplicate_tolerance=DUPLICATE_TOLERANCE,
                preflight_free_bytes=shutil.disk_usage(OUTPUT).free, reference_solver=tolerance)


def paths():
    return {name: OUTPUT / filename for name, filename in dict(plan='plan.json', models='freeze.json',
            archive='frozen_ml_m21.zip', forecasts='predictions.joblib', lock='preregistered.json').items()}


def prepare():
    registry = paths()
    if registry['lock'].exists():
        return verify()
    if (OUTPUT / 'reference_profiles').exists():
        raise ValueError('Reference profiles already exist without a model lock')
    free = shutil.disk_usage(OUTPUT).free
    if free < 3 * 1024**3:
        raise OSError('Fewer than 3 GiB free for concurrent CHEMAR temporary files')
    _, phase_path, d4_path, _, _, thermo, phase_bundle, frozen, _, _ = load_inputs()
    with closing(sqlite3.connect(DATABASE)) as conn:
        model_bytes = conn.execute("SELECT data FROM assets WHERE name='ml_model'").fetchone()[0]
        meta = json.loads(conn.execute("SELECT json FROM documents WHERE name='ml_protocol'").fetchone()[0])
    if meta['phase_sha256'] != sha256(phase_path) or meta['D4_sha256'] != sha256(d4_path):
        raise ValueError('The archived ML coefficients do not match the frozen phase model and D4')
    members = frozen_members(phase_path, d4_path)
    freeze = dict(created_utc=time_utc(), model='ML-M2.1', phase_node=0.46, retrained=False,
                  ml_model_sha256=digest(model_bytes).hexdigest(), files={p.as_posix():sha256(p) for p in members},
                  ml_protocol=meta)
    with ZipFile(registry['archive'], 'w', compression=ZIP_DEFLATED, compresslevel=5) as archive:
        archive.writestr('ml_model.joblib', model_bytes)
        archive.writestr('freeze.json', json.dumps(freeze, ensure_ascii=False, indent=2))
        for path in members:
            archive.write(path, path.as_posix())
    with ZipFile(registry['archive']) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Frozen ML-M2.1 archive is corrupt')
    atomic_json(registry['models'], freeze)
    plan = build_design()
    atomic_json(registry['plan'], plan)
    ml = joblib.load(BytesIO(model_bytes))
    forecast = []
    for case, x in zip(plan['cases'], phase_features(plan['cases'])):
        phase = predict_phase(phase_bundle, frozen, thermo, case)
        clock = model_clock(ml, phase, x)
        forecast.append((case['experiment_id'], clock))
    joblib.dump(forecast, registry['forecasts'], compress=3)
    lock = dict(registered_utc=time_utc(), locked_files={key:sha256(path) for key, path in registry.items() if key != 'lock'},
                sample_counts=COUNTS, metrics=METRICS, comparison='49 equal-phase CHEMAR crossings, errors at same physical times',
                full_horizon_s=1e-3, distribution=['median_absolute', 'mean_absolute', 'p95_absolute', 'maximum_absolute'],
                separate_cohorts=['sobol','boundary','boundary_face','boundary_edge'], physical_thresholds=LIMITS,
                post_export='adaptive scalar clock, reconstruct composition and pressure from frozen M2.1',
                comparison_to_ML='direct frozen predictions, no alignment and no fitting', controls=CONTROLS)
    atomic_json(registry['lock'], lock)
    print(f"Frozen predictions and {len(forecast)} blind states registered at {lock['registered_utc']}; {free/1e9:.1f} GB free", flush=True)
    return plan


def verify():
    registry = paths()
    lock = read_json(registry['lock'])
    for name, expected in lock['locked_files'].items():
        if sha256(registry[name]) != expected:
            raise ValueError(f'Frozen test artefact changed: {name}')
    freeze = read_json(registry['models'])
    for name, expected in freeze['files'].items():
        if sha256(Path(name)) != expected:
            raise ValueError(f'Frozen input or source changed: {name}')
    with closing(sqlite3.connect(DATABASE)) as conn:
        data = conn.execute("SELECT data FROM assets WHERE name='ml_model'").fetchone()[0]
        if digest(data).hexdigest() != freeze['ml_model_sha256']:
            raise ValueError('Model in the consolidated database changed after registration')
    return read_json(registry['plan'])


def solve(workers):
    plan = verify()
    time_path = OUTPUT / 'solver_started.json'
    if not time_path.exists():
        atomic_json(time_path, dict(utc=time_utc(), plan_sha256=sha256(paths()['plan'])))
    if read_json(time_path)['utc'] < read_json(paths()['lock'])['registered_utc']:
        raise ValueError('Solver start predates locked ML predictions')
    if shutil.disk_usage(OUTPUT).free < 3 * 1024**3:
        raise OSError('Fewer than 3 GiB free for concurrent CHEMAR temporary files')
    # Keep restart behavior of the established CHEMAR worker. Cached profiles are checked below before scoring.
    execute(OUTPUT, plan['cases'], workers, 'blind')


def metrics_table(rows):
    columns = ['group', 'metric', 'n', 'median', 'mean', 'p95', 'max']
    data = []
    for group in ('sobol', 'boundary', 'boundary_face', 'boundary_edge', 'all'):
        subset = [row for row in rows if group == 'all' or group in (row['cohort'], row['kind'])]
        for key in METRICS:
            values = abs(np.array([r[key] for r in subset if r[key] is not None], dtype=float))
            data.append(dict(zip(columns, (group, key, len(values), float(np.median(values)) if len(values) else None,
                         float(values.mean()) if len(values) else None, float(np.percentile(values, 95)) if len(values) else None,
                         float(values.max()) if len(values) else None))))
    return data


def publish(frames, archive_rows, plan, metadata):
    with NamedTemporaryFile(prefix='chemar-blind-', suffix='.sqlite', dir=DATABASE.parent, delete=False) as temp:
        stage = Path(temp.name)
    try:
        with closing(sqlite3.connect(DATABASE)) as source, closing(sqlite3.connect(stage)) as destination:
            source.backup(destination)
            for name, rows in frames.items():
                pd.DataFrame(rows).to_sql(name, destination, index=False, if_exists='replace')
            for table in ('trajectories','datasets','initial_states'):
                destination.execute(f"DELETE FROM {table} WHERE dataset IN ('blind_v1_sobol','blind_v1_boundary')")
            destination.executemany('INSERT INTO trajectories VALUES (?,?,?,?)', archive_rows)
            for group in ('sobol','boundary'):
                label = f'blind_v1_{group}'
                cases = [row for row in plan['cases'] if row['cohort'] == group]
                destination.execute('INSERT INTO datasets VALUES (?,?,?,?,?,?)', (label, len(cases), 1e-9,
                      'Новый слепой тест', (OUTPUT/'reference_profiles').as_posix(), metadata['reference_collection_sha256']))
                pd.DataFrame([dict(dataset=label, experiment_id=row['experiment_id'], cohort=group,
                             selected_12=False, **row['parameters']) for row in cases]).to_sql('initial_states', destination,
                             index=False, if_exists='append')
            destination.execute('INSERT OR REPLACE INTO documents VALUES (?,?)', ('blind_protocol', json.dumps(metadata)))
            destination.commit()
            if destination.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('Consolidated blind-test database is corrupt')
        stage.replace(DATABASE)
    finally:
        if stage.exists():
            stage.unlink()


def evaluate():
    plan = verify()
    registry = paths()
    lock = read_json(registry['lock'])
    run = read_json(OUTPUT / 'run_blind.json')
    ids = [c['experiment_id'] for c in plan['cases']]
    if run['errors'] or [r['experiment_id'] for r in run['records']] != ids:
        raise ValueError('Not all registered CHEMAR references finished')
    forecast = joblib.load(registry['forecasts'])
    if [i for i, _ in forecast] != ids:
        raise ValueError('Predictions do not match registered cases')
    _, _, _, _, _, _, _, model, _, _ = load_inputs()
    rows, physics, examples, references, hashes = [], [], [], [], []
    for case, (_, clock), solver in zip(plan['cases'], forecast, run['records']):
        i = case['experiment_id']
        if case['parameters'] != solver['parameters'] or case['save_every'] != solver['save_every']:
            raise ValueError('Reference solver metadata differs from the registration')
        file = OUTPUT / 'reference_profiles' / f'{i:04}.npz'
        hashes.append(sha256(file))
        with np.load(file, allow_pickle=False) as data:
            raw = data['trajectory']
        reference = make_reference(raw, model.thermo.names)
        phase = clock.phase
        targets, times = timing_marks(reference)
        scores = score(case, reference, 'frozen_ML_M21', clock.profile, clock.landmarks(targets),
                       endpoint(phase.base.end_temperature, phase.base.equilibrium, SPECIES))
        for key in ('t03', 'ignition'):
            scores[f'{key}_error_ns'] = None if scores[f'{key}_pred_us'] is None else (
                scores[f'{key}_pred_us'] - scores[f'{key}_ref_us']) * 1000.
        rows.append(dict(kind=case['kind'], nearest_previous_linf=case['nearest_previous_linf'], **scores))
        t, tem = adaptive_temperature_clock(clock)
        sample = np.unique(np.r_[np.linspace(0., 1e-3, 2049), np.linspace(.92*times[0], 1.1*times[-1], 1025),
                                 (t[:-1] + t[1:]) / 2, t])
        direct = clock.profile(sample)
        reconstructed = resample_phase_temperature(phase, t, tem, sample)
        for name, values in [('direct', direct), ('adaptive', reconstructed)]:
            audited, _, _, _ = audit_states(phase, values)
            physics.append(dict(experiment_id=i, cohort=case['cohort'], kind=case['kind'], mode=name,
                T_delta_from_direct_K=float(abs(values[:, 0] - direct[:, 0]).max()), adaptive_nodes=len(t),
                CHEMAR_solver_energy_rel=solver['relative_energy_max'], **audited))
        if i in CONTROLS:
            new_time = np.linspace(.93 * times[0], 1.10 * times[-1], 360)
            predicted = clock.profile(new_time)[:, 0]
            for tau, pv, rv in zip(new_time, predicted, interpolate(reference, new_time)[:, 1]):
                examples.append(dict(experiment_id=i, group=case['cohort'], kind=case['kind'], time_us=1e6 * tau,
                                     ML_K=float(pv), CHEMAR_K=float(rv)))
        references.append((f"blind_v1_{case['cohort']}", i, len(raw), packed(raw)))
    summary = metrics_table(rows)
    counts = {mode:{'passes':sum(row['balances_pass'] and row['admissible_pass'] and row['entropy_pass'] for row in physics if row['mode'] == mode),
                    'energy_rel_max':max(row['energy_rel'] for row in physics if row['mode'] == mode),
                    'max_T_change_K':max(row['T_delta_from_direct_K'] for row in physics if row['mode'] == mode)}
              for mode in ('direct','adaptive')}
    metadata = dict(lock=lock, reference_collection_sha256=digest(''.join(hashes).encode()).hexdigest(),
                    model_sha256=read_json(registry['models'])['ml_model_sha256'], solver_started_utc=read_json(OUTPUT/'solver_started.json')['utc'],
                    scored_utc=time_utc(), states=len(ids), prior_states=plan['prior_states'], reference_settings=plan['reference_solver'],
                    disk_preflight_free_bytes=plan['preflight_free_bytes'], physical_counts=counts, sobol_seed=plan['sobol_seed'],
                    boundary_seed=plan['boundary_seed'], min_prior_distance=min(c['nearest_previous_linf'] for c in plan['cases']))
    frames = dict(blind_case_errors=rows, blind_summary=summary, blind_thermodynamics=physics, blind_example_curves=examples)
    for name, records in frames.items():
        write_csv(OUTPUT / f'{name}.csv', records)
    atomic_json(OUTPUT / 'results.json', metadata)
    publish(frames, references, plan, metadata)
    print(f'Completed truly new blind score on {len(ids)} unmodified forecasts; thermodynamics: {counts}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','solve','evaluate','all'))
    parser.add_argument('--workers', type=int, default=8)
    a = parser.parse_args()
    if a.workers < 1:
        parser.error('--workers must be positive')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ('prepare','all'):
        prepare()
    if a.stage in ('solve','all'):
        solve(a.workers)
    if a.stage in ('evaluate','all'):
        evaluate()


if __name__ == '__main__':
    main()
