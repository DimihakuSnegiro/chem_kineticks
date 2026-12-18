"""Register and evaluate additional blind-test percentiles and matched serial timings."""

import argparse
from contextlib import closing
from io import BytesIO
from json import dumps
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
import pandas as pd

from chemar_blind_audit import OUTPUT, CONTROLS, paths, time_utc, verify
from chemar_m21_inverse import FRONT_Q, SPECIES, first_passage, load_inputs
from chemar_m21_study import phase_features, predict_phase
from chemar_ml_study import model_clock
from chemar_learning_data import initialise, process
from chemar_independent_evaluate import write_csv, interpolate
from chemar_research_data import DATABASE
from chemar_dataset.storage import atomic_json, read_json, sha256


LOCK = OUTPUT / 'supplement_protocol.json'
BENCHMARK_GRID = np.linspace(0., 1e-3, 2049)
SCORED_GROUPS = ('sobol', 'boundary', 'boundary_face', 'boundary_edge', 'all')


def register():
    verify()
    if LOCK.exists():
        protocol = read_json(LOCK)
        if (protocol['source_sha256'] != sha256(Path(__file__))
                or protocol['original_lock_sha256'] != sha256(paths()['lock'])):
            raise ValueError('The supplemental metrics code changed after registration')
        return protocol
    if (OUTPUT/'blind_summary.csv').exists() or (OUTPUT/'results.json').exists():
        raise ValueError('The supplemental metrics must be recorded before scoring')
    protocol = dict(registered_utc=time_utc(), source_sha256=sha256(Path(__file__)), original_lock_sha256=sha256(paths()['lock']),
                    metrics=['pointwise absolute errors', 'per-trajectory MAE', 'absolute relative errors of t03',
                             'median', 'p95', 'p99', 'maximum', 'direct and adaptive balance audit', 'paired acceleration'],
                    timing_ids=CONTROLS, grid_points=len(BENCHMARK_GRID), ml_repeats=5, detailed_repeats=1,
                    timing_reference='serial CHEMAR generation, native CSV, read, standard CSV',
                    timing_ML='UV, phase projection, coefficient prediction, 2049 samples and the same standard CSV',
                    timing_excludes='initial loading of models and libraries once per process',
                    evaluation='same fixed model, geometry and physical-time front locations')
    atomic_json(LOCK, protocol)
    print(f"Supplementary metrics and serial timing controls locked at {protocol['registered_utc']}", flush=True)
    return protocol


def solver_record(case):
    return {**case, 'group':'serial_timing', 'retain_front':False, 'retain_full':False, 'benchmark':True}


def benchmark():
    protocol = register()
    plan = verify()
    accuracy_run = read_json(OUTPUT/'run_blind.json')
    if accuracy_run['errors'] or len(accuracy_run['records']) != len(plan['cases']):
        raise ValueError('Finish the parallel accuracy generation before the serial runtime comparison')
    if shutil.disk_usage(OUTPUT).free < 3 * 1024**3:
        raise OSError('Fewer than 3 GiB free for benchmark CSVs')
    _, _, _, _, _, thermo, phase_bundle, model, _, _ = load_inputs()
    with ZipFile(paths()['archive']) as archive:
        ml = joblib.load(BytesIO(archive.read('ml_model.joblib')))
        controls = [case for case in plan['cases'] if case['experiment_id'] in protocol['timing_ids']]
        initialise(OUTPUT)
        names = model.thermo.names
        header = 'time_s,temperature_K,pressure_Pa,' + ','.join(f'c_{name}_mol_m3' for name in names)
        rows = []
        for case in controls:
            i = case['experiment_id']
            print(f'Serial timing control {i} ({case["kind"]})', flush=True)
            reference = process(solver_record(case))
            if reference['solver_s'] <= 0:
                raise ValueError('The serial C++ measurement has missing native wall time')
            x = phase_features([case])[0]
            measurements = []
            for _ in range(protocol['ml_repeats']):
                start = perf_counter()
                phase = predict_phase(phase_bundle, model, thermo, case)
                build = perf_counter() - start
                clock = model_clock(ml, phase, x)
                values = clock.profile(BENCHMARK_GRID)
                c = [values[:, SPECIES.index(name)+2] if name in SPECIES else np.zeros(len(values)) for name in names]
                data = np.column_stack((BENCHMARK_GRID, values[:, :2], *c))
                np.savetxt(OUTPUT/'benchmark'/f'{i:04}_ml.csv', data, fmt='%.16e', delimiter=',', header=header, comments='')
                measurements.append((perf_counter() - start, build))
            detail = reference['solver_s'] + reference['common_read_s'] + reference['common_export_s']
            surrogate, uv_build = np.median(np.asarray(measurements), axis=0)
            rows.append(dict(experiment_id=i, cohort=case['cohort'], kind=case['kind'], outputs=len(BENCHMARK_GRID),
                     chemar_native_s=reference['solver_s'], chemar_read_s=reference['common_read_s'],
                     chemar_common_export_s=reference['common_export_s'], chemar_total_s=detail,
                     ml_total_s=float(surrogate), ml_uv_projection_s=float(uv_build), speedup=float(detail / surrogate)))
            write_csv(OUTPUT / 'blind_timing.csv', rows)
            print(f'{i}: CHEMAR {detail:.2f} s, ML {surrogate:.4f} s', flush=True)
    atomic_json(OUTPUT/'blind_timing_done.json', dict(controls=list(protocol['timing_ids']), finished_utc=time_utc(),
                                                     timing_sha256=sha256(OUTPUT/'blind_timing.csv')))


def statistics(values):
    value = np.abs(np.asarray(values, dtype=float))
    return dict(n=len(value), median=float(np.median(value)), mean=float(value.mean()), rms=float(np.sqrt(np.mean(value**2))),
                p95=float(np.percentile(value,95)), p99=float(np.percentile(value,99)), maximum=float(value.max()))


def supplement():
    protocol = register()
    plan = verify()
    done = read_json(OUTPUT/'blind_timing_done.json')
    if done['timing_sha256'] != sha256(OUTPUT/'blind_timing.csv'):
        raise ValueError('Serial timing changed between measurement and publication')
    cases = pd.read_csv(OUTPUT/'blind_case_errors.csv')
    _, _, _, _, _, _, _, model, _, _ = load_inputs()
    names = model.thermo.names
    points, trajectories = [], []
    for case, (_, clock) in zip(plan['cases'], joblib.load(paths()['forecasts'])):
        i = case['experiment_id']
        with np.load(OUTPUT/'reference_profiles'/f'{i:04}.npz', allow_pickle=False) as ref:
            curve = ref['trajectory']
        horizon_rise = curve[-1, 1] - curve[0, 1]
        time = np.array([first_passage(curve[:,0], curve[:,1], curve[0,1] + q * horizon_rise) for q in FRONT_Q])
        reference = interpolate(curve, time)[:,1:]
        predicted = clock.profile(time)
        concentration = [predicted[:, SPECIES.index(name)+2] if name in SPECIES else np.zeros(len(time)) for name in names]
        delta = np.column_stack((predicted[:, :2], *concentration)) - reference
        readable = ('temperature_K', 'pressure_Pa', *names)
        for j, key in enumerate(readable):
            values = abs(delta[:,j])
            peak = max(1e-8 if j >= 2 else 1., float(curve[:,j+1].max()))
            identity = dict(experiment_id=i, cohort=case['cohort'], kind=case['kind'], channel=key)
            trajectories.append(dict(**identity, mae=float(values.mean()), nmae_pct=float(100*values.mean()/peak)))
            points.extend(dict(**identity, point=index, absolute_error=float(e)) for index, e in enumerate(values))
    detail, aggregate = pd.DataFrame(points), pd.DataFrame(trajectories)
    rows = []
    for group in SCORED_GROUPS:
        for scope, frame, field in [('pointwise_absolute',detail,'absolute_error'),
                                     ('per_case_MAE',aggregate,'mae'), ('per_case_nMAE_pct',aggregate,'nmae_pct')]:
            subset = frame if group == 'all' else frame[frame.cohort.eq(group) | frame.kind.eq(group)]
            for key, col in subset.groupby('channel'):
                rows.append(dict(group=group, scope=scope, channel=key, **statistics(col[field])))
        selected = cases if group == 'all' else cases[cases.cohort.eq(group) | cases.kind.eq(group)]
        for key in ('t03_error_pct','t03_error_ns','ignition_error_pct','ignition_error_ns','terminal_T_K_error'):
            values = selected[key].dropna().to_numpy()
            if len(values):
                rows.append(dict(group=group, scope='per_case_absolute', channel=key, **statistics(values)))
    write_csv(OUTPUT/'blind_extended_metrics.csv', rows)
    write_csv(OUTPUT/'blind_component_cases.csv', trajectories)
    with NamedTemporaryFile(prefix='chemar-timing-', suffix='.sqlite', dir=DATABASE.parent, delete=False) as temporary:
        stage = Path(temporary.name)
    try:
        with closing(sqlite3.connect(DATABASE)) as original, closing(sqlite3.connect(stage)) as new:
            original.backup(new)
            new.execute('INSERT OR REPLACE INTO documents VALUES (?,?)', ('blind_supplement_protocol', dumps(protocol)))
            for key, frame in [('blind_extended_metrics', pd.DataFrame(rows)), ('blind_component_cases', aggregate),
                               ('blind_timing', pd.read_csv(OUTPUT/'blind_timing.csv'))]:
                frame.to_sql(key, new, index=False, if_exists='replace')
            new.commit()
            if new.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('SQLite integrity check failed after blind metric publication')
        stage.replace(DATABASE)
    finally:
        if stage.exists():
            stage.unlink()
    print('Published P95, P99, component errors and serial timing to the audit data store', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register','benchmark','publish'))
    args = parser.parse_args()
    {'register':register,'benchmark':benchmark,'publish':supplement}[args.stage]()


if __name__ == '__main__':
    main()
