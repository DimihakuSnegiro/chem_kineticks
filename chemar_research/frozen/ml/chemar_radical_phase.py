"""Learn the CHEMAR thermal clock on D4 and evaluate against independent detailed trajectories."""

from itertools import product
import os

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures

from chemar_independent_evaluate import FrozenSurrogate, interpolate, measures, physical_audit, write_csv
from chemar_learning_study import FEATURE_SCALE, Geometry, evaluation, reference_profiles, summary
from chemar_precision_study import phase_fit, predict_time, read_references, staged_surrogate
from chemar_radical_equilibrium import OUTPUT, SOURCE, RADICALS, equilibrium
from chemar_independent_reference import frozen_paths
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from pilot_heat_release_fit import first_passage, inputs, set_composition


def features(cases, uv_temperature, uv_composition, thermo):
    mole_fractions = uv_composition / uv_composition.sum(axis=1, keepdims=True)
    channels = np.log(mole_fractions[:, [thermo.names.index(name) for name in RADICALS]])
    return np.column_stack((inputs(cases) / FEATURE_SCALE, uv_temperature, channels))


def coordinates(x, indices, center, scale, weight, anisotropy):
    values = (x[:, indices] - center) / scale
    values[:, 1:3] *= anisotropy
    values[:, 3:] *= weight
    return values


def kernel(x, y, radius):
    return np.exp(-cdist(x, y, 'sqeuclidean') / (2 * radius**2))


def train(x, y, config):
    indices = {'base':np.arange(3), 'uv_temperature':np.arange(4), 'radicals':np.arange(4, 7),
               'uv_and_radicals':np.arange(3, 7)}[config['features']]
    if config['features'] in ('radicals', 'uv_and_radicals'):
        indices = np.r_[np.arange(3), indices]
    center, scale = x[:, indices].mean(axis=0), x[:, indices].std(axis=0)
    z = coordinates(x, indices, center, scale, config['weight'], config['anisotropy'])
    basis = PolynomialFeatures(config['degree'])
    design = basis.fit_transform(z[:, :3])
    gram = kernel(z, z, config['radius'])
    gram.flat[::len(z) + 1] += config['ridge']
    chol = cho_factor(gram, check_finite=False)
    inverse_basis = cho_solve(chol, design, check_finite=False)
    inverse_y = cho_solve(chol, y, check_finite=False)
    mean = np.linalg.solve(design.T @ inverse_basis, design.T @ inverse_y)
    alpha = inverse_y - inverse_basis @ mean
    return dict(config=config, indices=indices, center=center, scale=scale, train_z=z, basis=basis, mean=mean, alpha=alpha)


def predict(fit, x):
    if 'frozen_gp' in fit:
        return fit['frozen_gp'].predict(x[:, :3])[:, None]
    config = fit['config']
    z = coordinates(x, fit['indices'], fit['center'], fit['scale'], config['weight'], config['anisotropy'])
    return fit['basis'].transform(z[:, :3]) @ fit['mean'] + kernel(z, fit['train_z'], config['radius']) @ fit['alpha']


def paired_rmse(delta, boundary):
    return [float(np.sqrt(np.mean(delta[pick]**2))) for pick in (~boundary, boundary)]


def tune(x, events, q, boundary):
    offsets = events[:, 1:] - events[:, :1]
    target = np.log(np.column_stack((events[:, 0], np.diff(events, axis=1))))
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=2901).split(x, boundary))
    trials, champions = [], {}
    fields = ('base', 'uv_temperature', 'radicals', 'uv_and_radicals')
    knobs = product(fields, (1., 2., 4.), (1e-13, 1e-11, 1e-8), (1, 2), (.10, .25, .60, 1.))
    for feature_set, radius, ridge, degree, anisotropy in knobs:
        for weight in (1.,) if feature_set == 'base' else (.04, .15, .40):
            cfg = dict(features=feature_set, radius=radius, ridge=ridge, degree=degree, weight=weight,
                       anisotropy=anisotropy)
            out = np.empty_like(target)
            for training, validation in folds:
                out[validation] = np.exp(predict(train(x[training], target[training], cfg), x[validation]))
            scalar = (out[:, 0] - events[:, 0]) * 1e9
            front = q[1:] <= .97
            durations = (np.cumsum(out[:, 1:], axis=1) - offsets)[:, front] * 1e9
            pairs = [paired_rmse(error, boundary) for error in (scalar, durations)]
            results = dict(**cfg, scalar_interior_rmse_ns=pairs[0][0], scalar_boundary_rmse_ns=pairs[0][1],
                           duration_interior_rmse_ns=pairs[1][0], duration_boundary_rmse_ns=pairs[1][1],
                           scalar_score=float(np.mean(np.square(pairs[0]))**.5),
                           duration_score=float(np.mean(np.square(pairs[1]))**.5))
            trials.append(results)
            for why in ('scalar', 'duration'):
                for key in (f'{why}_best', f'{why}_{feature_set}'):
                    best = champions.get(key)
                    if best is None or results[f'{why}_score'] < best[0][f'{why}_score']:
                        champions[key] = (results, cfg)
    fits = {name:train(x, target[:, :1] if name.startswith('scalar') else target[:, 1:], cfg)
            for name, (_, cfg) in champions.items()}
    return fits, {name:results for name, (results, _) in champions.items()}, trials


def assemble_geometry(cases, geometry, model, phase, increments, q):
    states = geometry.states
    steps = np.asarray(increments)
    if np.any(steps <= 0) or np.any(phase <= geometry.onset):
        raise ValueError('Predicted clock must be monotone and start after the induction anchor')
    clock_q = np.r_[0., q]
    clocks = np.column_stack((geometry.onset, phase, phase[:, None] + np.cumsum(steps, axis=1)))
    grid = states.grid
    center = grid <= q[-1]
    tail = grid[(grid > q[-1]) & (grid < 1)]
    rate = steps[:, -1] / np.log((1 - q[-2]) / (1 - q[-1]))
    time = np.column_stack((PchipInterpolator(clock_q, clocks, axis=1)(grid[center]),
                            clocks[:, -1:] + rate[:, None] * np.log((1 - q[-1]) / (1 - tail)),
                            clocks[:, -1] + 18 * rate))
    coefficient = model.coefficients['composition']
    if not hasattr(states, 'full_concentrations'):
        set_composition(states, coefficient, model.table['composition_degree'])
    result = []
    for i, case in enumerate(cases):
        values = np.column_stack((time[i], states.temperature[i], states.pressure[i], states.full_concentrations[i]))
        curve = np.vstack((states.full_reference[i], values[(time[i] > 0) & (time[i] < 1e-3)],
                           interpolate(values, np.array([1e-3]))))
        if not np.all(np.diff(curve[:, 0]) > 0):
            raise ValueError(f"Nonmonotone clock in case {case['experiment_id']}")
        result.append(curve)
    return result


def phaseclock(bundle, cases, geometry, model, *, use_frozen_gp=False):
    """Predict a trajectory with the saved validation-selected scalar and interval regressions."""
    states = geometry.states
    x = features(cases, states.temperature[:, -1], states.equilibrium, model.thermo)
    clock = bundle['fit']
    if use_frozen_gp:
        phase = predict_time(bundle['frozen_gp'], x[:, :3])
    else:
        phase = np.exp(predict(clock['scalar_best'], x)[:, 0])
    increments = np.exp(predict(clock['duration_best'], x))
    return assemble_geometry(cases, geometry, model, phase, increments, bundle['q'])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = FrozenSurrogate()
    plan = read_json(SOURCE / 'plan.json')
    _, paths = frozen_paths()
    thermo = load_yaml(paths['species'])
    train_cases = plan['training']['D4']
    uv_train = equilibrium(train_cases, model, thermo['species'], model.thermo.names)
    x = features(train_cases, uv_train['T_K'], np.column_stack([uv_train[name] for name in model.thermo.names]), model.thermo)
    with np.load(SOURCE / 'datasets/D4.npz', allow_pickle=False) as data:
        saved_q = data['q']
        keep = (saved_q >= .03) & (saved_q <= .999)
        q, time = saved_q[keep], data['time_s'][:, keep]
    boundary = np.array([row['original_group'] == 'boundary_train' for row in plan['train_sources']])
    fit, chosen, trials = tune(x, time, q, boundary)
    old_path = SOURCE / 'models/phase_D4_gp.joblib'
    prior = joblib.load(old_path)
    old = prior['estimator']
    oof = np.empty(len(x))
    for training, validation in StratifiedKFold(n_splits=4, shuffle=True, random_state=2901).split(x, boundary):
        gp_fold, _ = phase_fit('gp', prior['config'], x[training, :3], time[training, 0])
        oof[validation] = predict_time(gp_fold, x[validation, :3])
    gp_pairs = paired_rmse((oof - time[:, 0]) * 1e9, boundary)
    prior_cv = dict(features='base', scalar_interior_rmse_ns=gp_pairs[0], scalar_boundary_rmse_ns=gp_pairs[1],
                    scalar_score=float(np.mean(np.square(gp_pairs))**.5), implementation='frozen_gp')
    chosen['scalar_rbf_best'] = chosen['scalar_best']
    fit['scalar_rbf_best'] = fit['scalar_best']
    if prior_cv['scalar_score'] < chosen['scalar_best']['scalar_score']:
        chosen['scalar_best'] = prior_cv
        fit['scalar_best'] = dict(frozen_gp=old)
    cv = dict(selection=chosen, frozen_gp_cv=prior_cv, trials=trials, plan_sha256=sha256(SOURCE / 'plan.json'),
              D4_sha256=sha256(SOURCE / 'datasets/D4.npz'), matching='balanced RMSE of interior and boundary folds')
    atomic_json(OUTPUT / 'phase_cv.json', cv)
    top = {key:(entry['features'], entry[key.split('_')[0] + '_score']) for key, entry in chosen.items()}
    print(f'Cross-validation selection locked: {top}', flush=True)
    bundle = dict(fit=fit, q=q, frozen_gp=old, baseline_species_sha256=sha256(paths['species']), D4_sha256=cv['D4_sha256'])
    joblib.dump(bundle, OUTPUT / 'phase_model.joblib', compress=3)

    cases = [dict(case, group=case['cohort']) for case in plan['reference']]
    geometry = Geometry(cases, model)
    states = geometry.states
    xt = features(cases, states.temperature[:, -1], states.equilibrium, model.thermo)
    gp = predict_time(old, xt[:, :3])
    variants = {'frozen_gp':gp}
    variants.update({name:np.exp(predict(estimator, xt)[:, 0]) for name, estimator in fit.items() if name.startswith('scalar')})
    curves = {'frozen_gp':[staged_surrogate(model, case, phase)[0] for case, phase in zip(cases, gp)],
              'scalar_best':[staged_surrogate(model, case, phase)[0] for case, phase in zip(cases, variants['scalar_best'])]}
    curves['clock_best'] = phaseclock(bundle, cases, geometry, model)
    curves['clock_frozen_phase'] = phaseclock(bundle, cases, geometry, model, use_frozen_gp=True)
    for feature_set in ('base', 'uv_temperature', 'radicals', 'uv_and_radicals'):
        curves[f'clock_{feature_set}'] = assemble_geometry(cases, geometry, model, variants[f'scalar_{feature_set}'],
                                                           np.exp(predict(fit[f'duration_{feature_set}'], xt)), q)
    q3 = states.temperature[:, 0] + .03 * states.rise
    for name, value in curves.items():
        event = np.array([first_passage(curve, np.array([temp]))[0] for curve, temp in zip(value, q3)])
        key = 'frozen_gp' if name == 'clock_frozen_phase' else name.replace('clock_', 'scalar_', 1)
        expected = variants[key]
        if np.max(abs(event - expected)) > 1e-13:
            raise ValueError(f'Clock {name} changes the fitted first passage')
    refs = read_references(SOURCE, cases)
    ref_profiles = reference_profiles(cases, refs, geometry)
    truth = np.array([first_passage(ref, np.array([temp]))[0] for ref, temp in zip(refs, q3)])
    cohorts = np.array([case['cohort'] for case in cases])
    scalar_rows, scalar_cases, prof_rows, prof_cases = [], [], [], []
    for name, predicted in variants.items():
        errors = (predicted - truth) * 1e9
        for group in ('sobol', 'boundary'):
            scalar_rows.append(dict(model=name, cohort=group, **measures(errors[cohorts == group])))
        scalar_cases.extend(dict(model=name, cohort=case['cohort'], experiment_id=case['experiment_id'],
                                 ref_t03_s=float(t), prediction_s=float(a), t03_error_ns=float(d))
                            for case, t, a, d in zip(cases, truth, predicted, errors))
    base_shape = np.stack([curve[-1, 1:] for curve in curves['frozen_gp']])
    for name, predicted_curves in curves.items():
        final_shape = np.stack([curve[-1, 1:] for curve in predicted_curves])
        if not np.array_equal(base_shape, final_shape):
            raise ValueError(f'Clock {name} changed the equilibrium state')
        errors = evaluation(predicted_curves, ref_profiles, model.thermo)
        prof_rows.extend(summary(errors, name, len(x), 'same_frozen_state'))
        prof_cases.extend(dict(model=name, **record) for record in errors)
    audits = []
    for name in ('frozen_gp', 'clock_best', 'clock_frozen_phase'):
        for case, curve in zip(cases, curves[name]):
            audits.append(dict(model=name, experiment_id=case['experiment_id'], cohort=case['cohort'],
                               **physical_audit(model, curve)))
    for path, rows in (('phase_scalar_summary', scalar_rows), ('phase_scalar_cases', scalar_cases),
                       ('phase_physical_audit', audits),
                       ('phase_clock_summary', prof_rows), ('phase_clock_cases', prof_cases)):
        write_csv(OUTPUT / f'{path}.csv', rows)
    atomic_json(OUTPUT / 'phase_checks.json', dict(holdout_cases=len(cases), thermal_clock_nodes=len(q),
                final_state_bitwise_equal=True, max_element_error=states.element_error, max_energy_error=states.energy_error,
                baseline_gp_sha256=sha256(old_path)))


if __name__ == '__main__':
    main()
