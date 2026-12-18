"""Classical regression of the frozen M2.1 timing parameters on existing D4 data."""

from io import BytesIO
from itertools import product
import os
from pathlib import Path
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.model_selection import StratifiedKFold

from chemar_m21_inverse import (load_inputs, make_reference, read_training, score, endpoint, timing_marks,
                                 STANDARD_GRID, SOURCE, SPECIES)
from chemar_m21_study import predict_phase, phase_features
from chemar_m21_two_stage import (ANCHOR, HEAT_LANDMARKS, TwoStageClock, ThermalRelease, ridge, heat_basis,
                                   induction_basis, heat_observations, fit_heat, fit_induction, induction_time, fit_exponent)
from chemar_m21_two_stage_study import OUTPUT as TWO_STAGE, EARLY, FRACTIONS, passages
from chemar_precision_study import read_references
from chemar_independent_evaluate import interpolate
from chemar_dataset.storage import read_json, sha256


def fit_head(x, y, config):
    if config['algorithm'] == 'polynomial':
        basis = induction_basis(x, config['basis'])
        return dict(config=config, beta=ridge(basis, y, config['alpha']))
    coords = x * np.array([1., config['anisotropy'], config['anisotropy']])
    return dict(config=config, estimator=RBFInterpolator(coords, y, kernel='gaussian', degree=1,
                smoothing=config['alpha'], epsilon=config['epsilon']))


def predict_head(head, x):
    config = head['config']
    if config['algorithm'] == 'polynomial':
        return induction_basis(x, config['basis']) @ head['beta']
    return head['estimator'](x * np.array([1., config['anisotropy'], config['anisotropy']]))


def candidates():
    polynomials = [dict(algorithm='polynomial', basis=basis, alpha=alpha)
                   for basis, alpha in product(('cross', 'quadratic', 'quadratic_cubic_T'), (1e-7, .001))]
    rbfs = [dict(algorithm='RBF', anisotropy=a, alpha=r, epsilon=e) for a, r, e in
            product((.12, .35, 1.), (1e-10, 1e-7, 1e-4), (.4, .85))]
    return polynomials + rbfs


def thermal_time(coefficients, family, coordinates):
    # Coefficients are per trajectory. State dependence enters through the ML head.
    fit = dict(family=family, interactions=False, beta=np.r_[coefficients, np.zeros(3)])
    return ThermalRelease(fit, coordinates)


def select_heads(x, targets, widths, groups, observations, state_ids):
    train_folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=2901).split(x, groups))
    models, scores, oof_results = {}, [], []
    for head, target in targets.items():
        for configuration in candidates():
            predicted = np.empty_like(target)
            for train, validation in train_folds:
                predicted[validation] = predict_head(fit_head(x[train], target[train], configuration), x[validation])
            if head == 'induction':
                raw_delta = np.exp(predicted[:, 0]) - np.exp(target[:, 0])
                errors = raw_delta / widths
            else:
                deadline = np.stack([thermal_time(beta, head, x_i).elapsed_at_s(HEAT_LANDMARKS)
                                     for beta, x_i in zip(predicted, x)])
                raw_delta = (deadline - observations[:, 1:])[:, HEAT_LANDMARKS <= .97]
                errors = raw_delta / widths[:, None]
            inner, edge = (float(np.sqrt(np.mean(errors[mask]**2))) for mask in (~groups, groups))
            rms = float(np.hypot(inner, edge) / np.sqrt(2.))
            trial = dict(head=head, **configuration, interior_rmse_width=inner, boundary_rmse_width=edge,
                         score=rms, rmse_ns=float(1e9 * np.sqrt(np.mean(raw_delta**2))), selected=False)
            scores.append(trial)
            if head not in models or rms < models[head][0]['score']:
                models[head] = (trial, configuration, predicted)
    family = min(('poly4', 'spline'), key=lambda key:models[key][0]['score'])
    for head, (score_row, _, predicted) in models.items():
        score_row['selected'] = head in ('induction', family)
        if head == 'induction':
            for index, value, ref in zip(state_ids, predicted, targets[head]):
                oof_results.append(dict(head=head, experiment_id=int(index), t_ref_s=float(np.exp(ref[0])),
                                        t_oof_s=float(np.exp(value[0]))))
    return dict(family=family, induction=fit_head(x, targets['induction'], models['induction'][1]),
                heat=fit_head(x, targets[family], models[family][1])), pd.DataFrame(scores), pd.DataFrame(oof_results)


def model_clock(bundle, phase, x):
    onset, exponent = np.exp(predict_head(bundle['induction'], x[None, :])[0])
    if not 0. < exponent < 1.:
        raise ValueError('Predicted induction exponent is outside the accelerating phase interval')
    coefficients = predict_head(bundle['heat'], x[None, :])[0]
    return TwoStageClock(phase, float(onset), float(exponent), thermal_time(coefficients, bundle['family'], x))


def evaluate_ml():
    plan, phase_path, d4_path, _, _, thermo, phase_bundle, model, _, _ = load_inputs()
    archive_names = model.thermo.names
    train = plan['training']['D4']
    x = phase_features(train)
    previous = read_json(TWO_STAGE / 'model.json')
    with np.load(d4_path, allow_pickle=False) as d4:
        if list(d4['species']) != archive_names:
            raise ValueError('D4 must use the frozen detailed species order')
        references = [make_reference(np.column_stack((t, temperature, p, c)), archive_names) for t, temperature, p, c in
                      zip(d4['time_s'], d4['temperature_K'], d4['pressure_Pa'], d4['concentrations'])]
    phases = [predict_phase(phase_bundle, model, thermo, case) for case in train]
    targets = {name:[] for name in ('induction', 'poly4', 'spline')}
    widths, elapsed, heat_records, early_records = [], [], [], []
    early_basis = np.log(EARLY / ANCHOR)
    for phase, reference in zip(phases, references):
        time = passages(phase, reference, FRACTIONS)
        early = passages(phase, reference, EARLY)
        eta = np.log(early / time[0]) @ early_basis / (early_basis @ early_basis)
        if not 0. < eta < 1.:
            raise ValueError('D4 early times do not define a valid induction exponent')
        targets['induction'].append(np.log([time[0], eta]))
        obs = heat_observations(phase, FRACTIONS, time)
        heat_records.append(obs)
        early_records.append(early / time[0])
        widths.append(np.diff(passages(phase, reference, np.array([.1, .9])))[0])
        elapsed.append(obs.seconds)
        for family in ('poly4', 'spline'):
            design = heat_basis(obs.s, np.zeros(3), family, False)[:, :-3]
            targets[family].append(ridge(design, obs.thermal_log_rate, 1e-6))
    targets = {key:np.stack(value) for key, value in targets.items()}
    width, elapsed = np.asarray(widths), np.stack(elapsed)
    edge = np.array([state['original_group'] == 'boundary_train' for state in plan['train_sources']])
    state_ids = [case['experiment_id'] for case in train]
    bundle, cv, oof = select_heads(x, targets, width, edge, elapsed, state_ids)
    # Repeat the prior shared formula on exactly the same 200 states to isolate the data-size effect.
    orig_ind = previous['induction']
    orig_heat = previous['heat']
    shared_ind = fit_induction(x, np.exp(targets['induction'][:, 0]), orig_ind['kind'], orig_ind['alpha'])
    shared_heat = fit_heat(heat_records, x, orig_heat['family'], orig_heat['interactions'], orig_heat['alpha'])
    shared_eta = fit_exponent(EARLY, np.stack(early_records))
    print(f"ML: 200 D4 states, {bundle['family']} heat basis, holdout not read yet", flush=True)
    parameter_rows = []
    for case, log_parameters, coefficients in zip(train, targets['induction'], targets[bundle['family']]):
        parameter_rows.append(dict(experiment_id=case['experiment_id'], **case['parameters'],
                                   tau_s=float(np.exp(log_parameters[0])), eta=float(np.exp(log_parameters[1])),
                                   **{f'b{i}':float(v) for i, v in enumerate(coefficients)}))
    holdout = plan['reference']
    predicted = []
    for case, coords in zip(holdout, phase_features(holdout)):
        start = perf_counter()
        phase = predict_phase(phase_bundle, model, thermo, case)
        phase_time = perf_counter() - start
        start = perf_counter()
        clock = model_clock(bundle, phase, coords)
        inference = perf_counter() - start
        start = perf_counter()
        clock.profile(STANDARD_GRID)
        evaluation = perf_counter() - start
        control = TwoStageClock(phase, float(induction_time(shared_ind, coords)[0]), shared_eta,
                                ThermalRelease(shared_heat, coords))
        predicted.append((phase, clock, control, phase_time, inference, evaluation))
    # Models and predictions are ready before the independent CHEMAR curves are opened.
    holdout_raw = read_references(SOURCE, holdout)
    errors, timing, audits, examples = [], [], [], []
    controls = read_json(TWO_STAGE / 'protocol.json')['controls']
    for case, raw, (phase, clock, control, prep, infer, evaluation) in zip(holdout, holdout_raw, predicted):
        reference = make_reference(raw, archive_names)
        marks, mark_times = timing_marks(reference)
        equilibrium = endpoint(phase.base.end_temperature, phase.base.equilibrium, SPECIES)
        errors.append(score(case, reference, 'ML_D4', clock.profile, clock.landmarks(marks), equilibrium))
        errors.append(score(case, reference, 'shared_D4', control.profile, control.landmarks(marks), equilibrium))
        timing.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], phase_s=prep,
                           inference_s=infer, evaluation_s=evaluation, total_s=prep + infer + evaluation))
        audit_grid = np.unique(np.r_[STANDARD_GRID, clock.induction * np.geomspace(1e-5, 4., 241)])
        audits.append(dict(experiment_id=case['experiment_id'], cohort=case['cohort'], **clock.audit(audit_grid)))
        if case['experiment_id'] in controls:
            time = np.linspace(.91 * mark_times[0], 1.06 * mark_times[-1], 360)
            for t, ref, shared, value in zip(time, interpolate(reference, time)[:, 1], control.profile(time)[:, 0], clock.profile(time)[:, 0]):
                examples.append(dict(experiment_id=case['experiment_id'], time_us=float(t * 1e6), CHEMAR_K=float(ref),
                                     shared_D4_K=float(shared), ML_K=float(value)))
    binary = BytesIO()
    joblib.dump(bundle, binary, compress=3)
    meta = dict(learn_states=len(train), holdout_states=len(holdout), heat_basis=bundle['family'], D4_sha256=sha256(d4_path),
                plan_sha256=sha256(SOURCE / 'plan.json'), phase_sha256=sha256(phase_path),
                previous_induction=previous['induction']['kind'], previous_heat=previous['heat']['family'],
                estimator_induction=bundle['induction']['config'], estimator_heat=bundle['heat']['config'],
                shared_D4=dict(induction=shared_ind, heat=shared_heat, eta=shared_eta))
    frames = {'ml_cv':cv, 'ml_cv_induction_cases':oof, 'ml_training_targets':pd.DataFrame(parameter_rows),
              'ml_case_errors':pd.DataFrame(errors), 'ml_timing':pd.DataFrame(timing), 'ml_conservation':pd.DataFrame(audits),
              'ml_example_curves':pd.DataFrame(examples)}
    return frames, binary.getvalue(), meta
