"""Fit and validate two-stage timing without changing CHEMAR M2.1 phase states."""

from itertools import product
import os
from pathlib import Path
import platform
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import scipy

from chemar_m21_inverse import (OUTPUT as BASELINE_RESULTS, SOURCE, TRAIN_IDS, STANDARD_GRID, FIELDS, SPECIES,
                                 first_passage, timing_marks, endpoint, kin_parameters, make_reference,
                                 m21_case, m21_profile, load_inputs, read_training, score)
from chemar_m21_kinetics import KineticClock
from chemar_m21_study import OUTPUT as PHASE_SOURCE, predict_phase, phase_features
from chemar_m21_two_stage import (ANCHOR, TAIL, HEAT_GRID, HEAT_LANDMARKS, SPLINE_BREAKS, ArrheniusRelease,
                                   ThermalRelease, TwoStageClock, fit_exponent, fit_heat, fit_induction,
                                   heat_observations, induction_time)
from chemar_precision_study import read_references
from chemar_independent_evaluate import interpolate, write_csv
from chemar_dataset.storage import atomic_json, read_json, sha256


OUTPUT = Path('output/dataset_chemar_m21_two_stage_v1')
EARLY = np.array([.004166666666666667, .008333333333333333, .0125, .016666666666666666, .020833333333333333, .025])
FRACTIONS = np.r_[ANCHOR, HEAT_LANDMARKS]
RATE_TYPES = ('arrhenius', 'poly4', 'poly6', 'spline')


def passages(phase, reference, fractions):
    base = phase.base
    temperature = base.t0 + (base.end_temperature - base.t0) * fractions
    return np.array([first_passage(reference[:, 0], reference[:, 1], t) for t in temperature])


def induction_cv(x, anchor, width, case_ids):
    trials, forecasts = [], []
    for name, alpha in product(('linear', 'temperature2', 'temperature3', 'cross', 'quadratic', 'quadratic_cubic_T'), (1e-10, .001, .03)):
        oof = np.empty(len(anchor))
        for i in range(len(anchor)):
            indices = np.arange(len(anchor)) != i
            oof[i] = induction_time(fit_induction(x[indices], anchor[indices], name, alpha), x[i])[0]
        relative_width = (oof - anchor) / width
        trial = dict(kind=name, alpha=alpha, rmse_front_width=float(np.sqrt(np.mean(relative_width**2))),
                     rmse_ns=float(np.sqrt(np.mean((1e9 * (oof - anchor))**2))),
                     median_ae_pct=float(100 * np.median(abs(oof / anchor - 1))))
        trials.append(trial)
        forecasts.extend(dict(kind=name, alpha=alpha, experiment_id=key, predicted_s=float(t), reference_s=float(r))
                         for key, t, r in zip(case_ids, oof, anchor))
    selected = min(trials, key=lambda row:row['rmse_front_width'])
    for row in trials:
        row['selected'] = row is selected
    final = fit_induction(x, anchor, selected['kind'], selected['alpha'])
    return final, trials, forecasts


def heat_cv(kinetics, observations, x, width, case_ids):
    configs = [('arrhenius', False, 0.)]
    configs += [(family, interactions, alpha) for family, interactions, alpha in product(RATE_TYPES[1:], (False, True), (1e-7, 1e-5, .0003))]
    trials, forecasts = [], []
    for name, interactions, alpha in configs:
        errors, width_errors = [], []
        for i, observed in enumerate(observations):
            subset = np.arange(len(x)) != i
            fit = fit_heat([o for j, o in enumerate(observations) if j != i], x[subset], name, interactions, alpha)
            clock = ArrheniusRelease(fit, kinetics[i]) if name == 'arrhenius' else ThermalRelease(fit, x[i])
            predicted = clock.elapsed_at_s(FRACTIONS[1:])
            delta = (predicted - observed.seconds[1:]) / width[i]
            error = np.sqrt(np.mean(delta[HEAT_LANDMARKS <= .97]**2))
            t10, t90 = clock.elapsed_at_s(np.array([.10, .90]))
            error_width = (t90 - t10) / width[i] - 1
            errors.append(error)
            width_errors.append(error_width)
            forecasts.append(dict(family=name, interactions=interactions, alpha=alpha, experiment_id=case_ids[i],
                                  elapsed_rmse_relative_width=float(error), width_error_pct=float(100 * error_width)))
        trials.append(dict(family=name, interactions=interactions, alpha=alpha,
                           rms_elapsed_error_relative_width=float(np.sqrt(np.mean(np.square(errors)))),
                           median_width_error_pct=float(100 * np.median(np.abs(width_errors)))))
    best = min(trials, key=lambda row:row['rms_elapsed_error_relative_width'])
    for row in trials:
        row['selected'] = row is best
    final = fit_heat(observations, x, best['family'], best['interactions'], best['alpha'])
    arrhenius = fit_heat(observations, x, 'arrhenius')
    return final, arrhenius, trials, forecasts


def verify_analytic():
    # The constant-rate limit is analytically invertible, including the final tail.
    known = 4e5
    model = ThermalRelease(dict(family='poly4', interactions=False, beta=[np.log(known), 0., 0., 0., 0., 0., 0., 0.]),
                           np.zeros(3))
    s = np.array([ANCHOR, .15, .40, .9, .981, .999999])
    computed = model.elapsed_at_s(s)
    exact = np.log((1 - ANCHOR) / (1 - s)) / known
    time_error = float(np.max(abs(computed - exact)))
    phase_error = float(np.max(abs(model.progress(exact) - s)))
    if time_error > 1e-12 or phase_error > 1e-9:
        raise ValueError('The constant thermal rate limit failed')
    return dict(analytic_time_max_abs_s=time_error, analytic_phase_max_abs=phase_error)


def model_clocks(phase, kinetic, x, parameters):
    induction = float(induction_time(parameters['induction'], x)[0])
    exponent = parameters['early_exponent']
    current = np.array(parameters['baseline_arrhenius'])
    old_release = ArrheniusRelease(None, kinetic, current)
    arrhenius = ArrheniusRelease(parameters['post_induction_arrhenius'], kinetic)
    fit = parameters['heat']
    chosen = arrhenius if fit['family'] == 'arrhenius' else ThermalRelease(fit, x)
    return {'split_old_rate':TwoStageClock(phase, induction, exponent, old_release),
            'split_arrhenius':TwoStageClock(phase, induction, exponent, arrhenius),
            'split_selected':TwoStageClock(phase, induction, exponent, chosen)}


def evaluate(case, reference, phase, old, clocks, parameters):
    row, initial_clock = m21_case(case, reference, 'current', old, parameters['baseline_arrhenius'])
    baseline = lambda t:m21_profile(old, initial_clock, t)
    rows = [row]
    targets, _ = timing_marks(reference)
    eq = endpoint(phase.base.end_temperature, phase.base.equilibrium, SPECIES)
    true_anchor = float(passages(phase, reference, np.array([ANCHOR]))[0])
    selected = clocks['split_selected']
    oracle = TwoStageClock(phase, true_anchor, selected.exponent, selected.release)
    for label, clock in {**clocks, 'split_oracle_anchor':oracle}.items():
        results = score(case, reference, label, clock.profile, clock.landmarks(targets), eq)
        rows.append(results)
    return rows, baseline, oracle


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'figures').mkdir(exist_ok=True)
    plan, phase_path, d4_path, _, _, thermo, phase_bundle, model, train, train_phases = load_inputs()
    old_path = BASELINE_RESULTS / 'coefficients.json'
    baseline_parameters = kin_parameters(read_json(old_path)['joint'])
    train_raw = read_training(d4_path, model.thermo.names)
    train_kinetics = [KineticClock(phase) for phase in train_phases]
    training_x = phase_features(train)
    heat_times = [passages(p, r, FRACTIONS) for p, r in zip(train_phases, train_raw)]
    anchors = np.array([times[0] for times in heat_times])
    width = np.array([np.diff(passages(p, r, np.array([.10, .90])))[0] for p, r in zip(train_phases, train_raw)])
    early = np.stack([passages(p, r, EARLY) for p, r in zip(train_phases, train_raw)])
    exponent = fit_exponent(EARLY, early / anchors[:, None])
    induction, induction_trials, induction_oof = induction_cv(training_x, anchors, width, TRAIN_IDS)
    heats = [heat_observations(p, FRACTIONS, t) for p, t in zip(train_phases, heat_times)]
    fitted, arrhenius, heat_trials, heat_oof = heat_cv(train_kinetics, heats, training_x, width, TRAIN_IDS)
    parameters = dict(induction=induction, early_exponent=exponent, heat=fitted,
                      post_induction_arrhenius=arrhenius, baseline_arrhenius=baseline_parameters.tolist())
    for stem, records in [('induction_cv', induction_trials), ('heat_cv', heat_trials),
                          ('induction_cv_cases', induction_oof), ('heat_cv_cases', heat_oof)]:
        write_csv(OUTPUT / f'{stem}.csv', records)
    atomic_json(OUTPUT / 'model.json', parameters)
    print('Frozen model selected on 12 cases:', induction, fitted, flush=True)

    scores = []
    for c, phase, kinetic, x, r in zip(train, train_phases, train_kinetics, training_x, train_raw):
        rows, _, _ = evaluate(c, r, phase, kinetic, model_clocks(phase, kinetic, x, parameters), parameters)
        scores.extend(rows)

    cases = plan['reference']
    state_x = phase_features(cases)
    predicted = []
    for case, x in zip(cases, state_x):
        start = perf_counter()
        phase = predict_phase(phase_bundle, model, thermo, case)
        phase_s = perf_counter() - start
        start = perf_counter()
        baseline = KineticClock(phase)
        kinetic_s = perf_counter() - start
        clocks = model_clocks(phase, baseline, x, parameters)
        predicted.append((phase, baseline, clocks, phase_s, kinetic_s))
    # All predicted clocks are assembled before accessing any detailed holdout trajectories.
    references = read_references(SOURCE, cases)
    timing, verification, convergence, examples = [], [], [], {}
    controls = read_json(PHASE_SOURCE / 'protocol.json')['controls']
    for case, x, native, model_case in zip(cases, state_x, references, predicted):
        r = make_reference(native, model.thermo.names)
        phase, kinetic, clocks, phase_time, kinetic_time = model_case
        rows, baseline, oracle = evaluate(case, r, phase, kinetic, clocks, parameters)
        scores.extend(rows)
        selected = clocks['split_selected']
        time = np.unique(np.r_[STANDARD_GRID, selected.induction * np.geomspace(1e-6, 5, 513)])
        physical = selected.audit(time)
        near = selected.induction + np.array([-1e-12, 1e-12])
        jump = np.diff(selected.profile(near)[:, 0])[0]
        if jump < 0. or jump > 1.:
            raise ValueError('Two-stage temperature is discontinuous at the induction anchor')
        verification.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'],
                                 thermal_jump_across_2ps_K=float(jump), **physical))
        close = selected.profile(np.array([1e-3]))[0]
        end = endpoint(phase.base.end_temperature, phase.base.equilibrium, SPECIES)
        if not np.allclose(close, end, rtol=1e-8, atol=1e-8):
            raise ValueError('The split model did not reach the frozen equilibrium by 1 ms')
        for family in ('current', 'split_selected'):
            durations = []
            for _ in range(5):
                start = perf_counter()
                if family == 'current':
                    clock = kinetic.clock(baseline_parameters)
                    m21_profile(kinetic, clock, STANDARD_GRID)
                else:
                    rate = parameters['heat']
                    release = ArrheniusRelease(rate, kinetic) if rate['family'] == 'arrhenius' else ThermalRelease(rate, x)
                    TwoStageClock(phase, float(induction_time(induction, x)[0]), exponent, release).profile(STANDARD_GRID)
                durations.append(perf_counter() - start)
            numeric = float(np.median(durations))
            extra = kinetic_time if family == 'current' or fitted['family'] == 'arrhenius' else 0.
            timing.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], model=family, phase_s=phase_time,
                               temperature_grid_setup_s=extra, clock_and_sample_s=numeric, total_s=phase_time + extra + numeric))
        if case['experiment_id'] in controls or case['experiment_id'] in plan['benchmark_ids']:
            targets, marks = timing_marks(r)
            times = np.unique(np.r_[np.geomspace(max(marks[0] / 5, 1e-12), 1e-3, 450), np.linspace(.9 * marks[0], 1.07 * marks[-1], 500), marks])
            fine = (ArrheniusRelease(fitted, KineticClock(phase, 4001)) if fitted['family'] == 'arrhenius'
                    else ThermalRelease(fitted, x, 2 * (HEAT_GRID - 1) + 1))
            fine_clock = TwoStageClock(phase, selected.induction, exponent, fine)
            differences = fine_clock.profile(times) - selected.profile(times)
            convergence.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'],
                                    max_T_delta_K=float(abs(differences[:, 0]).max()),
                                    max_C_delta_mol_m3=float(abs(differences[:, 2:]).max()),
                                    max_timing_delta_ns=float(1e9 * np.max(abs(np.array(fine_clock.landmarks(targets)) - selected.landmarks(targets))))))
            if case['experiment_id'] in controls:
                i = case['experiment_id']
                examples[f'time_{i}'] = times
                examples[f'values_{i}'] = np.stack((interpolate(r, times)[:, 1:], baseline(times), selected.profile(times), oracle.profile(times)))
                examples[f'marks_{i}'] = marks
    for name, values in [('case_errors', scores), ('time_cost', timing), ('conservation', verification), ('grid_check', convergence)]:
        write_csv(OUTPUT / f'{name}.csv', values)
    np.savez_compressed(OUTPUT / 'control_curves.npz', **examples)
    atomic_json(OUTPUT / 'protocol.json', dict(train_ids=TRAIN_IDS, holdout_ids=[case['experiment_id'] for case in cases],
                controls=controls, anchor=ANCHOR, tail_start=TAIL, grid_size=HEAT_GRID, early_samples=EARLY.tolist(),
                heat_fractions=FRACTIONS.tolist(), spline_breaks=SPLINE_BREAKS.tolist(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, frozen_predictor_sha256=sha256(phase_path),
                D4_sha256=sha256(d4_path), plan_sha256=sha256(SOURCE / 'plan.json'),
                previous_kinetics_sha256=sha256(old_path), phase_protocol_sha256=sha256(PHASE_SOURCE / 'protocol.json'),
                study_sha256=sha256(Path(__file__)), model_code_sha256=sha256(Path(__file__).with_name('chemar_m21_two_stage.py')),
                **verify_analytic()))
    print('Completed 12 training and 118 independent trajectory comparisons', flush=True)


if __name__ == '__main__':
    main()
