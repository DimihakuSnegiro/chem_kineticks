"""Audit data separation and thermodynamics for the saved CHEMAR experiment."""

from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from zlib import decompress

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, distance
from scipy.special import xlogy
from sklearn.model_selection import StratifiedKFold

from chemar_independent_evaluate import interpolate
from chemar_dataset.storage import read_json, sha256
from chemar_m2 import M2Phase, SPECIES
from chemar_m21 import M21Phase
from chemar_m21_inverse import load_inputs, make_reference, timing_marks
from chemar_m21_study import predict_phase, phase_features
from chemar_ml_study import model_clock
from chemar_phase_resample import adaptive_temperature_clock, resample_phase_temperature
from chemar_research_data import DATABASE, OUT, SOURCE
from pilot_arrhenius_fit import R, STANDARD_PRESSURE


LIMITS = dict(mass_rel=1e-12, atoms_rel=1e-12, energy_rel=1e-8, eos_rel=1e-12,
              minimum_C=0., minimum_temperature_step_K=-1e-8, minimum_entropy_step_J_m3_K=-1e-8)
GRID = 2049
FINE = 8193


def coordinates(cases, names):
    return np.array([[case['parameters'][name] for name in names] for case in cases])


def normalized(values, bounds):
    return (values - bounds[:, 0]) / np.diff(bounds, axis=1).ravel()


def independence(conn, plan, meta):
    design_path = OUT / 'dataset_chemar_independent_v1/independent_design.json'
    learning_path = OUT / 'dataset_chemar_learning_v1/plan.json'
    phase_path = OUT / 'dataset_chemar_m21_v1/predictor.joblib'
    d4_path = SOURCE / 'datasets/D4.npz'
    design = read_json(design_path)
    calibration = read_json(learning_path)
    keys, bounds = design['parameter_order'], np.asarray(design['parameter_bounds'])
    tolerance = design['duplicate_tolerance_normalized']
    train, test = plan['training']['D4'], plan['reference']
    train_x, test_x = [coordinates(cases, keys) for cases in (train, test)]
    xn, yn = [normalized(data, bounds) for data in (train_x, test_x)]
    distance_train = distance.cdist(yn, xn, metric='chebyshev')
    within = distance.cdist(yn, yn, metric='chebyshev')
    np.fill_diagonal(within, np.inf)
    baseline_catalogue = []
    checks = []

    def record(label, passed, detail):
        checks.append(dict(check=label, passed=bool(passed), detail=str(detail)))

    for source in design['overlap_sources']:
        path = Path(source['plan'])
        states = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        baseline_catalogue.extend(states)
        matches = len(states) == source['records'] and sha256(path) == source['sha256']
        record('Исторический план ' + path.as_posix(), matches, len(states))
    historical = np.unique(coordinates(baseline_catalogue, keys), axis=0)
    old_distances = distance.cdist(yn, normalized(historical, bounds), metric='chebyshev')
    validation_cases = [case for case in calibration['cases'] if case['group'] in ('pilot_validation', 'new_validation')]
    validation = np.unique(coordinates(validation_cases, keys), axis=0)
    validation_distances = distance.cdist(yn, normalized(validation, bounds), metric='chebyshev')
    other_learning_cases = [case for case in calibration['cases'] if case['group'] in ('pilot_train', 'interior', 'boundary_train')]
    other_learning = np.unique(coordinates(other_learning_cases, keys), axis=0)
    learning_distances = distance.cdist(yn, normalized(other_learning, bounds), metric='chebyshev')
    training_distances = distance.cdist(xn, xn, metric='chebyshev')
    np.fill_diagonal(training_distances, np.inf)
    strict = [case for case in calibration['cases'] if case['group'] == 'strict_diagnostics']
    strict_overlap = int(np.sum(distance.cdist(normalized(coordinates(strict, keys), bounds), yn,
                                              metric='chebyshev').min(axis=1) <= tolerance))

    record('D4 and test have no near-exact duplicate', np.min(distance_train) > tolerance, distance_train.min())
    record('The test has no internal duplicate', np.min(within) > tolerance, within.min())
    record('D4 has no internal duplicate', np.min(training_distances) > tolerance, training_distances.min())
    record('No match with the initial historical catalogue', np.min(old_distances) > tolerance, old_distances.min())
    record('No match with the earlier learning validation', np.min(validation_distances) > tolerance, validation_distances.min())
    record('No match with the earlier learning training pool', np.min(learning_distances) > tolerance, learning_distances.min())
    record('Number of distinct historic states', len(historical) == design['prior_unique_states'], len(historical))
    record('Precision plan pins original test design', plan['independent_design_sha256'] == sha256(design_path), sha256(design_path))
    record('Precision plan pins earlier learning plan', plan['learning_plan_sha256'] == sha256(learning_path), sha256(learning_path))
    record('ML plan SHA-256', meta['plan_sha256'] == sha256(SOURCE / 'plan.json'), meta['plan_sha256'])
    record('ML D4 SHA-256', meta['D4_sha256'] == sha256(d4_path), meta['D4_sha256'])
    record('ML phase predictor SHA-256', meta['phase_sha256'] == sha256(phase_path), meta['phase_sha256'])
    for name, level in plan['training'].items():
        record(f'{name} uses the common 200 initial states', np.array_equal(coordinates(level, keys), train_x), len(level))
    record('Test matches the initial Sobol and boundary design', np.array_equal(coordinates(design['cases'], keys), test_x)
           and [r['experiment_id'] for r in design['cases']] == [r['experiment_id'] for r in test], len(test))
    stored = pd.read_sql_query('SELECT * FROM initial_states', conn)
    for key, cases in [('D4', train), ('test_sobol', [case for case in test if case['cohort'] == 'sobol']),
                       ('test_boundary', [case for case in test if case['cohort'] == 'boundary'])]:
        rows = stored[stored.dataset == key].sort_values('experiment_id')
        native = sorted(cases, key=lambda case:case['experiment_id'])
        record('Archived inputs ' + key, np.array_equal(rows[keys].to_numpy(), coordinates(native, keys)) and
               rows.experiment_id.tolist() == [c['experiment_id'] for c in native], len(rows))
    scores = pd.read_sql_query("SELECT * FROM ml_case_errors WHERE model='ML_D4'", conn).sort_values('experiment_id')
    record('ML result IDs and coordinates match the fixed holdout', np.array_equal(scores[keys].to_numpy(), test_x)
           and scores.experiment_id.tolist() == [c['experiment_id'] for c in test], len(scores))

    hashes_match = 0
    for case in test:
        i, label = case['experiment_id'], 'test_' + case['cohort']
        row = conn.execute('SELECT data FROM trajectories WHERE dataset=? AND experiment_id=?', (label, i)).fetchone()
        packed = np.load(BytesIO(decompress(row[0])), allow_pickle=False)
        with np.load(SOURCE / 'reference_profiles' / f'{i:04}.npz', allow_pickle=False) as ref:
            hashes_match += int(np.array_equal(ref['trajectory'], packed))
    record('Archived holdout curves equal the original detailed curves', hashes_match == len(test), hashes_match)

    stratum = np.array([row['original_group'] == 'boundary_train' for row in plan['train_sources']])
    folds = np.full(len(train), -1, dtype=int)
    for fold, (fitting, validation_idx) in enumerate(StratifiedKFold(4, shuffle=True, random_state=2901).split(xn, stratum)):
        folds[validation_idx] = fold
        folds_dist = distance.cdist(xn[fitting], xn[validation_idx], metric='chebyshev')
        record(f'CV fold {fold+1}: no duplicate state across train and validation', folds_dist.min() > tolerance,
               f'{len(fitting)}+{len(validation_idx)}')
    assignments = [dict(experiment_id=case['experiment_id'], cv_fold=int(fold + 1), boundary=bool(flag),
                        **case['parameters']) for case, fold, flag in zip(train, folds, stratum)]

    nearest = np.argmin(distance_train, axis=1)
    outside = Delaunay(xn).find_simplex(yn, tol=1e-10) < 0
    split = [dict(experiment_id=case['experiment_id'], cohort=case['cohort'], **case['parameters'],
                  nearest_D4_id=train[j]['experiment_id'], min_D4_normalized=float(distance_train[i, j]),
                  min_other_test_normalized=float(within[i].min()), min_historic_normalized=float(old_distances[i].min()),
                  min_older_validation_normalized=float(validation_distances[i].min()),
                  min_older_training_normalized=float(learning_distances[i].min()), outside_D4_convex_hull=bool(outside[i]))
             for i, (case, j) in enumerate(zip(test, nearest))]
    table = pd.DataFrame(split)
    summary = []
    for group, rows in [('all', table), *table.groupby('cohort')]:
        summary.append(dict(cohort=group, cases=len(rows), outside_hull=int(rows.outside_D4_convex_hull.sum()),
                            min_D4=float(rows.min_D4_normalized.min()), median_D4=float(rows.min_D4_normalized.median()),
                            min_test=float(rows.min_other_test_normalized.min()), min_historic=float(rows.min_historic_normalized.min()),
                            min_old_validation=float(rows.min_older_validation_normalized.min()),
                            min_old_training=float(rows.min_older_training_normalized.min())))
    return dict(audit_split_cases=table, audit_split_summary=pd.DataFrame(summary), audit_cv_folds=pd.DataFrame(assignments),
                audit_integrity=pd.DataFrame(checks)), dict(duplicate_tolerance=tolerance, bounds=bounds.tolist(), order=keys,
                older_validation_states=len(validation), older_train_states=len(other_learning), historical_states=len(historical),
                strict_diagnostic_states=len(strict), strict_diagnostic_overlap=strict_overlap)


def audit_states(phase, state):
    base, thermo = phase.base, phase.base.thermo
    t, p, c = state[:, 0], state[:, 1], state[:, 2:]
    u, g = thermo.thermo.energies(t)
    e = np.sum(c * u, axis=1)
    e_scale = max(1., abs(base.energy), np.sum(abs(base.initial_u * base.c0)))
    atom = base.c0 @ thermo.atoms
    atom_drift = np.max(abs(c @ thermo.atoms - atom) / np.maximum(1., atom), axis=0)
    exact_p = R * t * c.sum(axis=1)
    standard_s = (u + R * t[:, None] - g) / t[:, None]
    activity = c * (R * t[:, None] / STANDARD_PRESSURE)
    entropy = np.sum(c * standard_s - R * xlogy(c, activity), axis=1)
    result = dict(mass_rel=float(np.max(abs(c @ thermo.masses / (base.c0 @ thermo.masses) - 1))),
                  atoms_rel=float(atom_drift.max()), H_rel=float(atom_drift[0]), O_rel=float(atom_drift[1]), N_rel=float(atom_drift[2]),
                  energy_rel=float(np.max(abs(e - base.energy)) / e_scale), energy_abs_J_m3=float(np.max(abs(e - base.energy))),
                  eos_rel=float(np.max(abs(p / exact_p - 1))), eos_abs_Pa=float(np.max(abs(p - exact_p))),
                  minimum_C=float(c.min()), minimum_T_K=float(t.min()), maximum_T_K=float(t.max()),
                  minimum_temperature_step_K=float(np.min(np.diff(t))),
                  minimum_entropy_step_J_m3_K=float(np.min(np.diff(entropy))),
                  entropy_total_gain_J_m3_K=float(entropy[-1] - entropy[0]),
                  equilibrium_T_delta_K=float(t[-1] - base.end_temperature),
                  equilibrium_C_max_delta_mol_m3=float(np.max(abs(c[-1] - base.equilibrium))), n_samples=len(t))
    result['balances_pass'] = all(result[k] <= LIMITS[k] for k in ('mass_rel', 'atoms_rel', 'energy_rel', 'eos_rel'))
    result['admissible_pass'] = (result['minimum_C'] >= LIMITS['minimum_C'] and result['minimum_T_K'] >= thermo.thermo.lower
                                 and result['maximum_T_K'] <= thermo.thermo.upper
                                 and result['minimum_temperature_step_K'] >= LIMITS['minimum_temperature_step_K'])
    result['entropy_pass'] = result['minimum_entropy_step_J_m3_K'] >= LIMITS['minimum_entropy_step_J_m3_K']
    return result, (e - base.energy) / e_scale, p / exact_p - 1, entropy


def interpolation_checkpoint(clock, grid_count):
    grid = np.linspace(0., 1e-3, grid_count)
    exported = np.column_stack((grid, clock.profile(grid)))
    quarter = np.arange(4 * (grid_count - 1) + 1) / (4 * (grid_count - 1)) * grid[-1]
    return quarter, interpolate(exported, quarter)[:, 1:], exported


def thermodynamics(conn, plan, thermo, phase_bundle, model):
    ml_data = conn.execute("SELECT data FROM assets WHERE name='ml_model'").fetchone()[0]
    ml = joblib.load(BytesIO(ml_data))
    cases = plan['reference']
    rows, representative, exported_minus_direct = [], [], []
    cubes = phase_features(cases)
    for case, x in zip(cases, cubes):
        i = case['experiment_id']
        phase = predict_phase(phase_bundle, model, thermo, case)
        clock = model_clock(ml, phase, x)
        end = phase.base.end_temperature
        node_time = clock.landmarks(np.array([phase.temperature_nodes[1]]))[0]
        time = np.unique(np.r_[np.linspace(0., 1e-3, GRID), clock.induction, node_time,
                               np.linspace(.88 * clock.induction, 1.04 * (clock.induction + clock.release.elapsed[-1]), 1025),
                               clock.induction + np.array([-1.e-12, 1.e-12]), node_time + np.array([-1.e-12, 1.e-12])])
        direct = clock.profile(time)
        ref_raw = conn.execute('SELECT data FROM trajectories WHERE dataset=? AND experiment_id=?',
                               ('test_' + case['cohort'], i)).fetchone()[0]
        ref = make_reference(np.load(BytesIO(decompress(ref_raw)), allow_pickle=False), model.thermo.names)
        _, marks = timing_marks(ref)
        quarter, linear, exported = interpolation_checkpoint(clock, GRID)
        fine_quarter, fine_linear, _ = interpolation_checkpoint(clock, FINE)
        scalar = resample_phase_temperature(phase, exported[:, 0], exported[:, 1], quarter)
        t_adaptive, T_adaptive = adaptive_temperature_clock(clock)
        adaptive_query = np.unique(np.r_[quarter, fine_quarter, (t_adaptive[:-1] + t_adaptive[1:]) / 2])
        adaptive = resample_phase_temperature(phase, t_adaptive, T_adaptive, adaptive_query)
        for mode, times, state, nodes in [('direct_model', time, direct, len(time)),
                                         ('linear_export_2049', quarter, linear, GRID),
                                         ('linear_export_8193', fine_quarter, fine_linear, FINE),
                                         ('conservative_export_2049', quarter, scalar, GRID),
                                         ('conservative_adaptive', adaptive_query, adaptive, len(t_adaptive))]:
            result, energy_error, pressure_error, entropy = audit_states(phase, state)
            rows.append(dict(mode=mode, experiment_id=i, cohort=case['cohort'], CHEMAR_end_T_K=float(ref[-1, 1]),
                             model_UV_K=end, CHEMAR_equilibrium_residual_K=end - float(ref[-1, 1]), stored_nodes=nodes, **result))
            if mode != 'direct_model':
                expected = clock.profile(times)
                delta = expected - state
                exported_minus_direct.append(dict(mode=mode, experiment_id=i, cohort=case['cohort'],
                    T_max_delta_K=float(abs(delta[:, 0]).max()), C_max_delta_mol_m3=float(abs(delta[:, 2:]).max())))
            if i in (0, 9, 106) and mode in ('direct_model', 'linear_export_2049', 'conservative_adaptive'):
                keep = (times >= .92 * marks[0]) & (times <= 1.16 * marks[-1])
                if mode == 'conservative_adaptive':
                    keep &= np.arange(len(times)) % 4 == 0
                representative.extend(dict(experiment_id=i, mode=mode, time_us=1e6 * t, energy_rel=e, eos_rel=p, entropy_J_m3_K=s)
                                      for t, e, p, s in zip(times[keep], energy_error[keep], pressure_error[keep], entropy[keep]))
    inert = M2Phase(thermo, 1120., np.array([12., 6.5, .2, 0., 0., 0., 15.]))
    t = inert.t0 + .46 * (inert.end_temperature - inert.t0)
    prior = inert.at_temperature(np.array([t]))[1]
    prior[:, 3:6] *= 1.02
    geometry = M21Phase(inert, np.array([.46]), prior)
    state = np.column_stack(geometry.at_q(np.linspace(0., 1., 1025)))
    result, _, _, _ = audit_states(geometry, state)
    rows.append(dict(mode='synthetic_inert_N2', experiment_id=-1, cohort='synthetic', CHEMAR_end_T_K=None,
                     model_UV_K=inert.end_temperature, CHEMAR_equilibrium_residual_K=None, stored_nodes=1025, **result))
    thermo = pd.DataFrame(rows)
    summary = []
    for (mode, group), block in thermo.groupby(['mode', 'cohort']):
        extrema = {key:float(block[key].max()) for key in ('mass_rel','atoms_rel','energy_rel','eos_rel','energy_abs_J_m3','eos_abs_Pa')}
        minima = {key:float(block[key].min()) for key in ('minimum_C','minimum_temperature_step_K','minimum_entropy_step_J_m3_K')}
        summary.append(dict(mode=mode, cohort=group, cases=len(block), **extrema, **minima,
                            stored_nodes_max=int(block.stored_nodes.max()),
                            balances_passed=int(block.balances_pass.sum()), admissible_passed=int(block.admissible_pass.sum()),
                            entropy_passed=int(block.entropy_pass.sum()), samples=int(block.n_samples.sum())))
    return dict(audit_thermo_cases=thermo, audit_thermo_summary=pd.DataFrame(summary),
                audit_interpolation_difference=pd.DataFrame(exported_minus_direct), audit_thermo_examples=pd.DataFrame(representative))


def main():
    plan, _, _, _, _, thermo, bundle, model, _, _ = load_inputs()
    with closing(sqlite3.connect(DATABASE)) as conn:
        meta = json.loads(conn.execute("SELECT json FROM documents WHERE name='ml_protocol'").fetchone()[0])
        design, protocol = independence(conn, plan, meta)
        print('Overlap and split integrity checked', flush=True)
        tables = dict(**design, **thermodynamics(conn, plan, thermo, bundle, model))
        protocol.update(limits=LIMITS, export_nodes=[GRID,FINE], number_internal_checks_each_export_interval=3,
                        data_set_fresh_for_structure=False, trajectory_generation=False, ml_training=False,
                        thermodata_reference_pressure_Pa=STANDARD_PRESSURE, audit_source_sha256=sha256(Path(__file__)),
                        phase_resampler_sha256=sha256(Path(__file__).with_name('chemar_phase_resample.py')))
        with NamedTemporaryFile(prefix='chemar-audit-', suffix='.sqlite', dir=DATABASE.parent, delete=False) as temp:
            stage = Path(temp.name)
        try:
            with closing(sqlite3.connect(stage)) as new:
                conn.backup(new)
                for name, table in tables.items():
                    table.to_sql(name, new, index=False, if_exists='replace')
                new.execute('INSERT OR REPLACE INTO documents VALUES (?,?)', ('audit_protocol', json.dumps(protocol)))
                new.commit()
                if new.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise RuntimeError('Audit database failed its integrity check')
            conn.close()
            stage.replace(DATABASE)
        finally:
            if stage.exists():
                stage.unlink()
    print('Audit results are saved in the central CHEMAR database', flush=True)


if __name__ == '__main__':
    main()
