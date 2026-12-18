"""Consolidate the CHEMAR research datasets, principal results and ML experiment."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from zlib import compress

import numpy as np
import pandas as pd

from chemar_ml_study import evaluate_ml
from chemar_m21_inverse import SOURCE, TRAIN_IDS
from chemar_dataset.storage import read_json, sha256


NOTEBOOKS = Path('notebooks')
DATABASE = NOTEBOOKS / 'chemar_results.sqlite'
OUT = Path('output')
TABLES = {
    'pilot_comparison':('pilot','comparative_errors.csv'), 'pilot_cases':('pilot','test_errors_by_experiment.csv'),
    'independent_metrics':('independent','comparative_metrics.csv'),
    'precision_models':('precision','dataset_model_table.csv'), 'precision_phase':('precision','phase_table.csv'),
    'precision_timing':('precision','timing.csv'), 'phase_transfer':('precision','phase_transfer.csv'),
    'learning_strict':('learning','strict_comparison.csv'), 'learning_matrix':('learning','study/matrix.csv'),
    'reversible_summary':('reversible','summary.csv'), 'radical_summary':('radical_phase','equilibrium_summary.csv'),
    'radical_contributions':('radical_phase','radical_contributions.csv'), 'dense_phase':('radical_phase','phase_clock_summary.csv'),
    'm0_svd':('arrhenius','multistart.csv'), 'm0_summary':('arrhenius','summary.csv'),
    'm2_summary':('m2_arrhenius','summary.csv'), 'm2_m21_phase':('m21','summary.csv'),
    'm21_peaks':('m21','radical_peaks.csv'), 'm21_conservation':('m21','conservation.csv'),
    'inverse_summary':('m21_arrhenius','summary.csv'), 'inverse_svd':('m21_arrhenius','identifiability.csv'),
    'inverse_profile':('m21_arrhenius','energy_profiles.csv'), 'inverse_profile_refined':('m21_arrhenius','energy_profiles_refined.csv'),
    'two_stage_summary':('m21_two_stage','summary.csv'), 'two_stage_cases':('m21_two_stage','case_errors.csv'),
    'two_stage_heat_cv':('m21_two_stage','heat_cv.csv'), 'two_stage_time':('m21_two_stage','time_cost.csv'),
}
DOCUMENTS = {
    'm0_coefficients':('arrhenius','coefficients.json'), 'm2_gate':('m2_arrhenius','gate.json'),
    'm21_selection':('m21','selection.json'), 'inverse_coefficients':('m21_arrhenius','coefficients.json'),
    'inverse_synthetic':('m21_arrhenius','synthetic.json'), 'two_stage_model':('m21_two_stage','model.json'),
}
FIGURES = {'phase_geometry':('m21','figures/predicted_phase.png'), 'inverse_rates':('m21_arrhenius','figures/effective_rate.png'),
           'two_stage_fronts':('m21_two_stage','figures/temperature_fronts.png')}


def source(stem, name):
    if stem == 'pilot':
        return Path('models/pilot_v1') / name
    return OUT / f'dataset_chemar_{stem}_v1' / name


def write_history(conn):
    provenance = []
    for key, (stem, name) in TABLES.items():
        path = source(stem, name)
        pd.read_csv(path).to_sql(key, conn, index=False, if_exists='fail')
        provenance.append(dict(name=key, path=path.as_posix(), sha256=sha256(path)))
    conn.execute('CREATE TABLE documents (name TEXT PRIMARY KEY, json TEXT NOT NULL)')
    conn.execute('CREATE TABLE assets (name TEXT PRIMARY KEY, mime TEXT NOT NULL, data BLOB NOT NULL)')
    for key, (stem, name) in DOCUMENTS.items():
        path = source(stem, name)
        conn.execute('INSERT INTO documents VALUES (?, ?)', (key, path.read_text(encoding='utf-8')))
        provenance.append(dict(name=key, path=path.as_posix(), sha256=sha256(path)))
    for key, (stem, name) in FIGURES.items():
        path = source(stem, name)
        conn.execute('INSERT INTO assets VALUES (?, ?, ?)', (key, 'image/png', path.read_bytes()))
    pd.DataFrame(provenance).to_sql('result_sources', conn, index=False)


def packed(array):
    stream = BytesIO()
    np.save(stream, array, allow_pickle=False)
    return compress(stream.getvalue(), level=5)


def write_datasets(conn):
    plan = read_json(SOURCE / 'plan.json')
    conn.execute('''CREATE TABLE trajectories (
        dataset TEXT NOT NULL, experiment_id INTEGER NOT NULL, points INTEGER NOT NULL,
        data BLOB NOT NULL, PRIMARY KEY(dataset, experiment_id)) WITHOUT ROWID''')
    main, state_rows = [], []
    for level in ('D1', 'D2', 'D3', 'D4'):
        filename = SOURCE / 'datasets' / f'{level}.npz'
        with np.load(filename, allow_pickle=False) as d:
            names = ['time_s', 'temperature_K', 'pressure_Pa', *d['species'].tolist()]
            arrays = [np.column_stack((t, temp, p, c)) for t, temp, p, c in
                      zip(d['time_s'], d['temperature_K'], d['pressure_Pa'], d['concentrations'])]
            ids = [row['experiment_id'] for row in plan['training'][level]]
            conn.executemany('INSERT INTO trajectories VALUES (?, ?, ?, ?)',
                             ((level, i, len(curve), packed(curve)) for i, curve in zip(ids, arrays)))
        main.append(dict(dataset=level, trajectories=len(ids), rtol=plan['levels'][level]['settings']['relative_tolerance'],
                         group='200 общих обучающих состояний', source=filename.as_posix(), sha256=sha256(filename)))
    for i, case in enumerate(plan['training']['D4']):
        state_rows.append(dict(dataset='D4', experiment_id=case['experiment_id'], cohort=plan['train_sources'][i]['original_group'],
                               selected_12=case['experiment_id'] in TRAIN_IDS, **case['parameters']))
    references = SOURCE / 'reference_profiles'
    for cohort in ('sobol','boundary'):
        selected = [row for row in plan['reference'] if row['cohort'] == cohort]
        key = f'test_{cohort}'
        for case in selected:
            i = case['experiment_id']
            with np.load(references / f'{i:04}.npz', allow_pickle=False) as ref:
                curve = ref['trajectory']
                conn.execute('INSERT INTO trajectories VALUES (?, ?, ?, ?)', (key, i, len(curve), packed(curve)))
            state_rows.append(dict(dataset=key, experiment_id=i, cohort=cohort, selected_12=False, **case['parameters']))
        main.append(dict(dataset=key, trajectories=len(selected), rtol=1e-9, group='Проверка по CHEMAR',
                         source=references.as_posix(), sha256=None))
    pd.DataFrame(main).to_sql('datasets', conn, index=False)
    pd.DataFrame(state_rows).to_sql('initial_states', conn, index=False)
    return names


def main():
    import json

    NOTEBOOKS.mkdir(exist_ok=True)
    frames, estimator, meta = evaluate_ml()
    with NamedTemporaryFile(prefix='chemar-data-', suffix='.sqlite', dir=NOTEBOOKS, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with closing(sqlite3.connect(staged)) as conn, conn:
            write_history(conn)
            names = write_datasets(conn)
            conn.execute('INSERT INTO documents VALUES (?, ?)', ('ml_protocol', json.dumps(meta)))
            conn.execute('INSERT INTO documents VALUES (?, ?)', ('trajectory_columns', json.dumps(names)))
            conn.execute('INSERT INTO assets VALUES (?, ?, ?)', ('ml_model', 'application/x-joblib', estimator))
            for table, frame in frames.items():
                frame.to_sql(table, conn, index=False)
            if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('Consolidated CHEMAR database failed its integrity check')
        staged.replace(DATABASE)
    finally:
        if staged.exists():
            staged.unlink()
    print(f'Saved the CHEMAR catalog and results to {DATABASE}', flush=True)


if __name__ == '__main__':
    main()
