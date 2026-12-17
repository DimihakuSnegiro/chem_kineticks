"""Identify and validate a modified-Arrhenius clock on frozen CHEMAR M2.1."""

import argparse
import csv
import os
from pathlib import Path
import platform
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
import scipy
from scipy.optimize import least_squares, lsq_linear

from chemar_arrhenius_study import (OUTPUT as LEGACY, SOURCE, LOWER, UPPER, WEIGHTS, Observation,
                                    first_passage, fits, initial_guess, objective, profile_energy)
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from chemar_global_reaction import E_SCALE, N_SCALE, R, GlobalReaction, Isochore, coefficients, SPECIES as LEGACY_SPECIES
from chemar_independent_evaluate import FrozenSurrogate, interpolate, write_csv
from chemar_independent_reference import frozen_paths
from chemar_learning_study import Geometry
from chemar_m2 import M2Thermo, SPECIES
from chemar_m2_study import (FRONT_Q, FIELDS, CONC_FLOOR, PRESSURE_FLOOR, chemistry, dynamic_values, species_matrix)
from chemar_m21_kinetics import GRID_SIZE, Z_MAX, KineticClock, rate_features
from chemar_m21_study import OUTPUT as PHASE_SOURCE, TRAIN_IDS, predict_phase
from chemar_precision_study import read_references
from chemar_radical_phase import OUTPUT as SURROGATE_SOURCE, phaseclock
from chemar_reversible_study import ReversibleReaction, event_time


OUTPUT = Path('output/dataset_chemar_m21_arrhenius_v1')
STANDARD_GRID = np.linspace(0., 1e-3, 2049)


def kin_parameters(entry):
    return np.array([entry['ln_k_1100'], entry['n'] / N_SCALE, entry['Ea_J_mol'] / (E_SCALE * R)])


def make_reference(native, names):
    c = species_matrix(native[:, 3:], names, SPECIES)
    return np.column_stack((native[:, :2], native[:, 2], c))


def make_observation(case, kinetic, curve):
    # The historical M0 functional uses H2, O2 and H2O as its concentration channels.
    targets = curve[0, 1] + np.array([400., .03 * (curve[-1, 1] - curve[0, 1])])
    if np.any(targets >= kinetic.phase.base.end_temperature) or np.any(targets > curve[:, 1].max()):
        raise ValueError(f'Missing training threshold for state {case["experiment_id"]}')
    return Observation(case, kinetic, curve[:, [0, 1, 3, 4, 5, 9]])


def m21_profile(kinetic, clock, time):
    temperature, c = kinetic.profile(clock, time)
    return np.column_stack((temperature, chemistry(R * temperature * c.sum(axis=1), c, SPECIES)))


def timing_marks(curve):
    t, temperature = curve[:, :2].T
    t0 = temperature[0]
    rise = temperature[-1] - t0
    targets = t0 + np.array([.03 * rise, 400., .10 * rise, .90 * rise])
    return targets, np.array([first_passage(t, temperature, threshold) for threshold in targets])


def m21_marks(kinetic, clock, targets):
    return [None if target >= kinetic.phase.base.end_temperature else
            float(np.interp(kinetic.positions(np.array([target]))[0], kinetic.z, clock)) for target in targets]


def synthetic(phase, optimisation_log):
    truth = np.array([5., .12, 1.5])
    fitting = KineticClock(phase)
    refined = KineticClock(phase, 4 * (GRID_SIZE - 1) + 1)
    detailed = refined.clock(truth)
    horizon = max(1e-3, 1.05 * detailed[-1])
    time = np.unique(np.r_[0., detailed[1:], horizon, np.geomspace(1e-13, horizon, 15001)])
    curve = np.column_stack((time, m21_profile(refined, detailed, time)))
    result = fits('synthetic', [make_observation(dict(experiment_id='synthetic'), fitting, curve)], optimisation_log)
    coarse = fitting.clock(result.x)
    predicted = m21_profile(fitting, coarse, time)
    difference = predicted - curve[:, 1:]
    temperature = np.linspace(phase.base.t0, phase.base.end_temperature, 513)
    max_k_error = float(np.max(abs(np.expm1(rate_features(temperature) @ (result.x - truth)))))
    balance = clock_audit(fitting, coarse, time)
    exact = coefficients(truth)
    estimated = coefficients(result.x)
    if max_k_error > .01 or np.max(abs(result.x - truth)) > .025 or not np.array_equal(predicted[-1, 2:], phase.base.equilibrium):
        raise RuntimeError(f'Synthetic recovery failed: {exact} vs {estimated}, max k error {max_k_error}')
    numeric = dict(max_k_relative_error=max_k_error, max_T_error_K=float(abs(difference[:, 0]).max()),
                   max_species_error_mol_m3=float(abs(difference[:, 2:]).max()), mse=float(2 * result.cost), **balance)
    return exact, estimated, numeric


def clock_audit(kinetic, clock, time):
    phase = kinetic.phase
    t, c = kinetic.profile(clock, time)
    base = phase.base
    thermo = base.thermo
    mass = c @ thermo.masses
    atom = c @ thermo.atoms
    initial_atoms = base.c0 @ thermo.atoms
    u = np.sum(c * thermo.energies(t), axis=1)
    energy_scale = max(1., abs(base.energy), np.sum(abs(base.c0 * base.initial_u)))
    metrics = dict(mass_rel=float(np.max(abs(mass / (base.c0 @ thermo.masses) - 1))),
                   elements_rel=float(np.max(abs(atom - initial_atoms) / np.maximum(1., initial_atoms))),
                   energy_rel=float(np.max(abs(u - base.energy)) / energy_scale), minimum_C=float(c.min()),
                   min_T_K=float(t.min()), max_T_K=float(t.max()), min_time_step_s=float(np.min(np.diff(clock))),
                   min_temperature_step_K=float(np.min(np.diff(t))))
    if (np.any(~np.isfinite(clock)) or metrics['min_time_step_s'] < 0 or metrics['min_temperature_step_K'] < -1e-9
            or metrics['minimum_C'] < 0 or max(metrics['mass_rel'], metrics['elements_rel']) > 1e-12
            or metrics['energy_rel'] > 1e-8):
        raise ValueError(f'Invalid kinetic trajectory: {metrics}')
    return metrics


def score(case, reference, label, values, milestones, terminal_eq, shift=None):
    t0 = reference[0, 1]
    rise = reference[-1, 1] - t0
    raw_time, raw_temperature = reference[:, :2].T
    targets, times = timing_marks(reference)
    front_time = np.array([first_passage(raw_time, raw_temperature, t0 + q * rise) for q in FRONT_Q])
    ref = interpolate(reference, np.r_[front_time, raw_time[-1]])[:, 1:]
    predicted = values(np.r_[front_time, raw_time[-1]])
    group = case.get('cohort', 'train')
    row = dict(model=label, cohort=group, experiment_id=case['experiment_id'], **case['parameters'],
               front_available=bool(np.isfinite(predicted[:-1, :]).all()), terminal_available=bool(np.isfinite(predicted[-1, :]).all()),
               unreachable_landmarks=sum(t is None for t in milestones), phase_shifted_T_mae_K=None,
               reference_induction_to_front_ratio=float(times[0] / (times[3] - times[2])))
    scale = np.maximum(reference[:, 2:].max(axis=0), [PRESSURE_FLOOR, *([CONC_FLOOR] * len(SPECIES))])
    for i, field in enumerate(('T_K', *FIELDS)):
        error = predicted[:-1, i] - ref[:-1, i]
        row[f'front_{field}_mae'] = float(abs(error).mean()) if row['front_available'] else None
        row[f'terminal_{field}_error'] = float(predicted[-1, i] - ref[-1, i]) if row['terminal_available'] else None
        end = terminal_eq[i]
        row[f'equilibrium_{field}_error'] = float(end - ref[-1, i]) if end is not None else None
        if i > 0:
            row[f'front_{field}_nmae_pct'] = 100 * row[f'front_{field}_mae'] / scale[i - 1] if row['front_available'] else None
    for name, predicted_time, actual in zip(('t03', 'ignition', 't10', 't90'), milestones, times):
        row[f'{name}_pred_us'] = None if predicted_time is None else 1e6 * predicted_time
        row[f'{name}_ref_us'] = 1e6 * actual
        row[f'{name}_error_pct'] = None if predicted_time is None else 100 * (predicted_time / actual - 1)
    if milestones[2] is not None and milestones[3] is not None:
        width = milestones[3] - milestones[2]
        row['front_width_error_pct'] = 100 * (width / (times[3] - times[2]) - 1)
        row['model_induction_to_front_ratio'] = None if milestones[0] is None or width <= 0 else milestones[0] / width
    else:
        row.update(front_width_error_pct=None, model_induction_to_front_ratio=None)
    if shift is not None and milestones[0] is not None:
        # A posteriori translation, used only to localize phase vs shape errors.
        aligned = values(np.maximum(0., front_time + milestones[0] - times[0]))[:, 0]
        row['phase_shifted_T_mae_K'] = float(abs(aligned - ref[:-1, 0]).mean())
    return row


def endpoint(temperature, concentrations, names):
    concentrations = np.asarray(concentrations)
    if temperature is None:
        return [None, None, *species_matrix(concentrations[None, :], names, SPECIES)[0].tolist()]
    return np.r_[temperature, chemistry(np.array([R * temperature * concentrations.sum()]), concentrations[None, :], names)[0]]


def m21_case(case, reference, name, kinetic, parameters):
    clock = kinetic.clock(parameters)
    base = kinetic.phase.base
    thresholds, _ = timing_marks(reference)
    result = score(case, reference, name, lambda t:m21_profile(kinetic, clock, t), m21_marks(kinetic, clock, thresholds),
                   endpoint(base.end_temperature, base.equilibrium, SPECIES), shift=True)
    return result, clock


def grid_check(kinetic, parameters, thresholds, observed_times):
    fine = KineticClock(kinetic.phase, 2 * (GRID_SIZE - 1) + 1)
    a, b = kinetic.clock(parameters), fine.clock(parameters)
    m0, m1 = m21_marks(kinetic, a, thresholds), m21_marks(fine, b, thresholds)
    ta, ca = kinetic.profile(a, observed_times)
    tb, cb = fine.profile(b, observed_times)
    return dict(max_timing_delta_ns=float(1e9 * np.max(abs(np.asarray(m0) - m1))),
                max_T_delta_K=float(abs(ta - tb).max()), max_C_delta_mol_m3=float(abs(ca - cb).max()),
                knot_delta_ns=float(1e9 * abs(a[GRID_SIZE - 1] - b[fine.grid_size - 1])))


def compare_legacy(case, reference, obsolete, parameters):
    start = perf_counter()
    initial = species_matrix(reference[:1, 3:], SPECIES, LEGACY_SPECIES)[0]
    old = Isochore(obsolete, reference[0, 1], initial)
    m0_build = perf_counter() - start
    start = perf_counter()
    reversed_reaction = ReversibleReaction(old)
    m1_build = m0_build + perf_counter() - start
    thresholds, _ = timing_marks(reference)
    comparison, runtime = [], []
    for label, geometry, reversed_path, build in [('M0', old, None, m0_build), ('M1_fixed_M0', reversed_reaction, reversed_reaction, m1_build)]:
        duration = []
        for _ in range(5):
            start = perf_counter()
            clock = geometry.clock(parameters)
            dynamic_values(old, clock, STANDARD_GRID, reversed_path)
            duration.append(perf_counter() - start)
        runtime.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], model=label,
                            preparation_s=build, sampled_clock_s=float(np.median(duration)), total_s=build + float(np.median(duration))))
        limit = reversed_reaction.equilibrium_extent if reversed_path else old.limit
        marks = [event_time(old, geometry.z, clock, limit, target) for target in thresholds]
        stationary = (endpoint(reversed_reaction.equilibrium_temperature, reversed_reaction.equilibrium_c, LEGACY_SPECIES) if reversed_path
                      else endpoint(None if old.truncated else old.end_temperature, old.composition(old.limit), LEGACY_SPECIES))
        comparison.append(score(case, reference, label, lambda t:dynamic_values(old, clock, t, reversed_path)[0], marks, stationary))
    return comparison, runtime


def load_inputs():
    plan = read_json(SOURCE / 'plan.json')
    phase_path = PHASE_SOURCE / 'predictor.joblib'
    source_phase = read_json(PHASE_SOURCE / 'selection.json')
    bundle = joblib.load(phase_path)
    if (source_phase['chosen_n'] != 1 or list(bundle['fractions']) != [.46]
            or tuple(source_phase['training_ids']) != TRAIN_IDS):
        raise ValueError('The frozen phase model must match the 46% one-knot M2.1 experiment')
    _, paths = frozen_paths()
    d4_path = SOURCE / 'datasets/D4.npz'
    if bundle['data_sha256'] != sha256(d4_path) or bundle['thermo_sha256'] != sha256(paths['species']):
        raise ValueError('Frozen phase predictor inputs do not match this experiment')
    previous = read_json(LEGACY / 'coefficients.json')
    definitions = [*load_yaml(paths['species'])['species'], previous['nitrogen_thermo']]
    thermo = M2Thermo(definitions)
    model = FrozenSurrogate()
    cases = [plan['training']['D4'][i] for i in TRAIN_IDS]
    phases = [predict_phase(bundle, model, thermo, case) for case in cases]
    return plan, phase_path, d4_path, previous, definitions, thermo, bundle, model, cases, phases


def read_training(d4_path, names):
    with np.load(d4_path, allow_pickle=False) as d:
        if list(d['species']) != names:
            raise ValueError('Unexpected D4 species order')
        return [make_reference(np.column_stack((d['time_s'][i], d['temperature_K'][i], d['pressure_Pa'][i], d['concentrations'][i])), names)
                for i in TRAIN_IDS]


def refine_profiles(blocks, fitted, coarse):
    records = []
    detailed_grid = (1., 2.5, 5., 7.5, 10., 15., 20., 30., 40., 50., 65., 80.)
    for label, observations in blocks.items():
        residual = objective(observations)
        known = kin_parameters(fitted[label])
        best_loss = min(float(row['loss']) for row in coarse if row['fit'] == label)
        previous = known[:2]
        for energy in detailed_grid:
            e = energy * 1000 / (R * E_SCALE)
            def fixed(p):
                return residual(np.r_[p, e])
            starters = (previous, known[:2], initial_guess(observations, (known[1], e))[:2])
            attempts = [least_squares(fixed, start, bounds=(LOWER[:2], UPPER[:2]), max_nfev=180,
                                      ftol=2e-8, xtol=2e-8, gtol=2e-8) for start in starters]
            chosen = min(attempts, key=lambda fit:fit.cost)
            previous = chosen.x
            loss = float(2 * chosen.cost)
            records.append(dict(fit=label, **coefficients(np.r_[chosen.x, e]), loss=loss, loss_ratio=loss / best_loss))
    write_csv(OUTPUT / 'energy_profiles_refined.csv', records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine-profile', action='store_true', help='Refine an existing profile close to the lower energy bound')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'figures').mkdir(exist_ok=True)
    plan, phase_path, d4_path, previous, definitions, thermo, bundle, model, cases, phases = load_inputs()
    names = model.thermo.names
    surrogate_path = SURROGATE_SOURCE / 'phase_model.joblib'
    if args.refine_profile:
        kinetics = [KineticClock(phase) for phase in phases]
        train = read_training(d4_path, names)
        observations = [make_observation(case, kinetic, observed) for case, kinetic, observed in zip(cases, kinetics, train)]
        surrogate_curves = [make_reference(raw, names) for raw in phaseclock(joblib.load(surrogate_path), cases, Geometry(cases, model), model)]
        surrogate = [make_observation(case, kinetic, curve) for case, kinetic, curve in zip(cases, kinetics, surrogate_curves)]
        with (OUTPUT / 'energy_profiles.csv').open(encoding='utf-8', newline='') as stream:
            coarse = list(csv.DictReader(stream))
        refine_profiles(dict(joint=observations, joint_surrogate=surrogate), read_json(OUTPUT / 'coefficients.json'), coarse)
        protocol_path = OUTPUT / 'protocol.json'
        protocol = read_json(protocol_path)
        atomic_json(protocol_path, dict(**protocol, refined_profile_study_sha256=sha256(Path(__file__))))
        return
    obsolete = GlobalReaction(definitions)
    old_params = kin_parameters(previous['joint'])
    optim, profiles = [], []
    actual, recovered, verification = synthetic(phases[0], optim)
    atomic_json(OUTPUT / 'synthetic.json', dict(expected=actual, recovered=recovered, checks=verification))
    print('Synthetic verification completed', verification, flush=True)

    kinetics = [KineticClock(phase) for phase in phases]
    train = read_training(d4_path, names)
    observations = [make_observation(case, kinetic, observed) for case, kinetic, observed in zip(cases, kinetics, train)]
    log_rate, diagnosis, lookup = [], [], {}
    for case, kinetic, reference in zip(cases, kinetics, train):
        identifier = case['experiment_id']
        rows = kinetic.diagnostic(reference[:, 0], reference[:, 1])
        points = [row for row in rows if row['accepted']]
        if len(points) < 10:
            raise ValueError(f'Insufficient derivative diagnostics for training state {identifier}')
        lookup[identifier] = points
        log_rate.extend(dict(experiment_id=identifier, **row) for row in rows)
        x = rate_features([row['T_K'] for row in points])
        y = np.array([row['ln_k_eff'] for row in points])
        fit = lsq_linear(x, y, bounds=(LOWER, UPPER))
        linear = np.linalg.lstsq(x, y, rcond=None)[0]
        diagnosis.append(dict(experiment_id=identifier, accepted=len(points), rejected=len(rows) - len(points),
                              max_log_rate_span=float(np.ptp(y)), rmse_log=float(np.sqrt(np.mean((x @ fit.x - y)**2))),
                              unconstrained_rmse_log=float(np.sqrt(np.mean((x @ linear - y)**2))), **coefficients(fit.x)))

    results = {f'individual_{i}':fits(f'individual_{i}', [observation], optim) for i, observation in zip(TRAIN_IDS, observations)}
    results['joint'] = fits('joint', observations, optim)
    print('12 individual and joint detailed fits completed', flush=True)
    full_surrogate = joblib.load(surrogate_path)
    surrogate_curves = [make_reference(raw, names) for raw in phaseclock(full_surrogate, cases, Geometry(cases, model), model)]
    surrogate = [make_observation(case, kinetic, curve) for case, kinetic, curve in zip(cases, kinetics, surrogate_curves)]
    results['joint_surrogate'] = fits('joint_surrogate', surrogate, optim)
    for multiplier, label in ((.5, 'half_time_weight'), (2., 'double_time_weight')):
        results[label] = fits(label, observations, optim, shapes=[(0., 1.5)], warm=results['joint'].x,
                              weights=(1., 1., multiplier, multiplier))
    for omit in range(3):
        label = f'without_{TRAIN_IDS[omit]}'
        results[label] = fits(label, observations[:omit] + observations[omit + 1:], optim, shapes=[(0., 1.5)], warm=results['joint'].x)
    for label, block in (('joint', observations), ('joint_surrogate', surrogate),
                         (f'individual_{TRAIN_IDS[0]}', observations[:1])):
        profile_energy(label, block, results[label], profiles)
    print('Sensitivity and likelihood profiles completed', flush=True)
    fitted = {key:coefficients(result.x) for key, result in results.items()}
    atomic_json(OUTPUT / 'coefficients.json', fitted)
    refine_profiles(dict(joint=observations, joint_surrogate=surrogate), fitted, profiles)

    scores, timing, balances, checking = [], [], [], []
    for case, kinetic, reference in zip(cases, kinetics, train):
        for desc, key in (('individual_on_own_train', f'individual_{case["experiment_id"]}'),
                          ('joint_on_train', 'joint'), ('surrogate_fit_on_detailed_train', 'joint_surrogate')):
            scores.append(m21_case(case, reference, desc, kinetic, results[key].x)[0])
        pts = lookup[case['experiment_id']]
        x = rate_features([row['T_K'] for row in pts])
        y = np.array([row['ln_k_eff'] for row in pts])
        row = next(row for row in diagnosis if row['experiment_id'] == case['experiment_id'])
        row['inverse_individual_rmse_log'] = float(np.sqrt(np.mean((x @ results[f'individual_{case["experiment_id"]}'].x - y)**2)))
        row['inverse_joint_rmse_log'] = float(np.sqrt(np.mean((x @ results['joint'].x - y)**2)))

    holdout = plan['reference']
    controls = read_json(PHASE_SOURCE / 'protocol.json')['controls']
    data_curves = {}
    for case, native in zip(holdout, read_references(SOURCE, holdout)):
        reference = make_reference(native, names)
        start = perf_counter()
        kinetic = KineticClock(predict_phase(bundle, model, thermo, case))
        setup = perf_counter() - start
        for key, result in results.items():
            row, clock = m21_case(case, reference, f'M21_{key}', kinetic, result.x)
            scores.append(row)
        joint = results['joint'].x
        times = []
        for _ in range(5):
            start = perf_counter()
            clock = kinetic.clock(joint)
            m21_profile(kinetic, clock, STANDARD_GRID)
            times.append(perf_counter() - start)
        timing.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], model='M21_joint',
                           preparation_s=setup, sampled_clock_s=float(np.median(times)), total_s=setup + float(np.median(times))))
        balances.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], **clock_audit(kinetic, clock,
                        np.unique(np.r_[STANDARD_GRID, clock[(clock >= 0.) & (clock <= 1e-3)]]))))
        leg, perf = compare_legacy(case, reference, obsolete, old_params)
        scores.extend(leg)
        timing.extend(perf)
        if case['experiment_id'] in controls or case['experiment_id'] in plan['benchmark_ids']:
            thresholds, landmarks = timing_marks(reference)
            time = np.unique(np.r_[np.geomspace(max(landmarks[0] / 10, 1e-12), 1e-3, 500),
                                   np.linspace(.95 * landmarks[0], 1.05 * landmarks[-1], 400), landmarks])
            checking.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'],
                                 **grid_check(kinetic, joint, thresholds, time)))
            if case['experiment_id'] in controls:
                old = Isochore(obsolete, reference[0, 1], species_matrix(reference[:1, 3:], SPECIES, LEGACY_SPECIES)[0])
                rev = ReversibleReaction(old)
                data_curves[f'time_{case["experiment_id"]}'] = time
                data_curves[f'values_{case["experiment_id"]}'] = np.stack([interpolate(reference, time)[:, 1:],
                    dynamic_values(old, old.clock(old_params), time)[0], dynamic_values(old, rev.clock(old_params), time, rev)[0],
                    m21_profile(kinetic, clock, time), m21_profile(kinetic, kinetic.clock(results['joint_surrogate'].x), time)])
                data_curves[f'front_{case["experiment_id"]}'] = landmarks[[0, -1]]

    for name, records in [('multistart', optim), ('energy_profiles', profiles), ('case_errors', scores), ('timing', timing),
                          ('conservation', balances), ('grid_check', checking), ('k_eff_points', log_rate), ('k_eff_fits', diagnosis)]:
        write_csv(OUTPUT / f'{name}.csv', records)
    np.savez_compressed(OUTPUT / 'control_curves.npz', **data_curves)
    atomic_json(OUTPUT / 'protocol.json', dict(train_ids=TRAIN_IDS, holdout_ids=[c['experiment_id'] for c in holdout], controls=controls,
                weights=WEIGHTS, bounds=[LOWER.tolist(), UPPER.tolist()], phase_node=.46, grid_points_per_segment=GRID_SIZE, z_max=Z_MAX,
                synthetic_refinement=4, lifetime_s=1e-3, comparison_grid_points=len(STANDARD_GRID), solver=plan['levels']['D4'],
                phase_sha256=sha256(phase_path), surrogate_sha256=sha256(surrogate_path), plan_sha256=sha256(SOURCE / 'plan.json'),
                D4_sha256=sha256(d4_path), study_sha256=sha256(Path(__file__)),
                clock_sha256=sha256(Path(__file__).with_name('chemar_m21_kinetics.py')),
                python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__))
    print('118 holdout states evaluated', flush=True)


if __name__ == '__main__':
    main()
