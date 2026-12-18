"""Inverse Arrhenius study using existing CHEMAR trajectories and a frozen phase surrogate."""

import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.optimize import differential_evolution, least_squares

from chemar_independent_evaluate import FrozenSurrogate, write_csv
from chemar_independent_reference import frozen_paths
from chemar_precision_study import FEATURE_SCALE, inputs, predict_time, read_references, staged_surrogate
from chemar_global_reaction import GlobalReaction, Isochore, R, SPECIES, E_SCALE, coefficients
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256


SOURCE = Path('output/dataset_chemar_precision_v1')
OUTPUT = Path('output/dataset_chemar_arrhenius_v1')
WEIGHTS = (1., 1., 1., 1.)
LOWER = np.array([-100., -5., 0.])
UPPER = np.array([100., 5., 18.])
START_SHAPES = [(-2., 2.), (-1., 6.), (-.5, .3), (0., 1.5), (0., 8.), (1., 4.), (2., 12.)]


def first_passage(time, temperature, target):
    hits = np.flatnonzero(temperature >= target)
    if not len(hits) or hits[0] == 0:
        raise ValueError(f'Trajectory does not cross {target:.3f} K after the initial time')
    i = hits[0]
    return np.interp(target, temperature[i - 1:i + 1], time[i - 1:i + 1])


class Observation:
    def __init__(self, case, geometry, curve):
        self.case = case
        self.geometry = geometry
        self.horizon = float(curve[-1, 0])
        t, temperature = curve[:, 0], curve[:, 1]
        self.rise = float(temperature[-1] - temperature[0])
        targets = temperature[0] + np.array([400., .03 * self.rise])
        self.events = np.array([first_passage(t, temperature, target) for target in targets])
        self.event_positions = geometry.positions(targets)
        fractions = np.linspace(.03, .97, 49)
        front = np.array([first_passage(t, temperature, temperature[0] + f * self.rise) for f in fractions])
        self.times = np.r_[np.linspace(0, front[0], 9, endpoint=False), front]
        self.reference = np.column_stack([np.interp(self.times, t, column) for column in curve[:, 1:].T])
        # The radical species have no state in this model. N2 has a separate conservation check.
        self.scales = np.max(curve[:, 2:5], axis=0)
        self.end_temperature = float(temperature[-1])
        self.structure = np.column_stack((fractions, curve[0, 1] + fractions * self.rise,
                                         *[np.interp(front, t, c) for c in curve[:, 2:5].T]))

    def residual(self, parameters, weights=WEIGHTS):
        clock = self.geometry.clock(parameters)
        t, c = self.geometry.profile(clock, self.times)
        marks = np.interp(self.event_positions, self.geometry.z, clock)
        dt = (t - self.reference[:, 0]) / self.rise
        dc = (c[:, :3] - self.reference[:, 1:4]) / self.scales
        events = np.log(marks / self.events)
        return np.r_[np.sqrt(weights[0] / dt.size) * dt,
                     np.sqrt(weights[1] / dc.size) * dc.ravel(),
                     np.sqrt(weights[2:]) * events]

    def scores(self, parameters):
        clock = self.geometry.clock(parameters)
        t, c = self.geometry.profile(clock, self.times)
        marks = np.interp(self.event_positions, self.geometry.z, clock)
        tail_t, _ = self.geometry.profile(clock, np.array([self.horizon]))
        beyond_thermo = self.geometry.truncated and self.horizon > clock[-1]
        middle = slice(9, 58)
        shape_pos = self.geometry.positions(self.structure[:, 1])
        shape_c = self.geometry.composition(-self.geometry.limit * np.expm1(-shape_pos))[:, :3]
        species_error = np.abs(c[:, :3] - self.reference[:, 1:4])[middle].mean(axis=0)
        return dict(front_T_mae_K=float(np.mean(abs(t[middle] - self.reference[middle, 0]))),
                    front_T_rmse_K=float(np.sqrt(np.mean((t[middle] - self.reference[middle, 0])**2))),
                    front_H2_mae_mol_m3=float(species_error[0]), front_O2_mae_mol_m3=float(species_error[1]),
                    front_H2O_mae_mol_m3=float(species_error[2]),
                    same_T_H2O_mae_mol_m3=float(np.mean(abs(shape_c[:, 2] - self.structure[:, 4]))),
                    ignition_relative_pct=float(100 * (marks[0] / self.events[0] - 1)),
                    phase_relative_pct=float(100 * (marks[1] / self.events[1] - 1)),
                    ignition_delta_us=float(1e6 * (marks[0] - self.events[0])),
                    phase_delta_us=float(1e6 * (marks[1] - self.events[1])),
                    final_T_bias_K=None if beyond_thermo else float(tail_t[0] - self.end_temperature),
                    thermo_limit_time_us=float(1e6 * clock[-1]) if self.geometry.truncated else None,
                    front_points_outside_thermo=int(np.sum(self.times[middle] > clock[-1])) if self.geometry.truncated else 0,
                    final_outside_thermo=bool(beyond_thermo), complete_conversion_outside_thermo=self.geometry.truncated,
                    complete_conversion_T_bias_lower_bound_K=float(self.geometry.end_temperature - self.end_temperature))


def spread_indices(points, count):
    scaled = (points - points.min(axis=0)) / np.ptp(points, axis=0)
    chosen = [int(np.argmin(np.linalg.norm(scaled - .5, axis=1)))]
    while len(chosen) < count:
        separation = np.linalg.norm(scaled[:, None] - scaled[chosen], axis=2).min(axis=1)
        chosen.append(int(np.argmax(separation)))
    return chosen


def initial_guess(observations, shape):
    estimate = []
    for observation in observations:
        clock = observation.geometry.clock([0., *shape])
        mark = np.interp(observation.event_positions[1], observation.geometry.z, clock)
        estimate.append(np.log(mark / observation.events[1]))
    return np.r_[np.clip(np.median(estimate), LOWER[0] + 1, UPPER[0] - 1), shape]


def objective(observations, weights=WEIGHTS):
    def residual(parameters):
        return np.concatenate([obs.residual(parameters, weights) for obs in observations]) / np.sqrt(len(observations))
    return residual


def global_start(residual, observations, energy=None):
    # Express the search coordinate for the rate as a phase offset so that the
    # population visits the thin basin around the measured ignition times.
    def expand(parameters):
        shape = parameters[1:] if energy is None else (parameters[1], energy)
        center = initial_guess(observations, shape)[0]
        return np.r_[np.clip(center + parameters[0], LOWER[0], UPPER[0]), shape]

    def loss(parameters):
        error = residual(expand(parameters))
        return error @ error

    bounds = [(-1.5, 1.5), (LOWER[1], UPPER[1])]
    if energy is None:
        bounds.append((LOWER[2], UPPER[2]))
    state = differential_evolution(loss, bounds, seed=42, popsize=12, maxiter=95 if energy is None else 38,
                                   tol=1e-6, polish=False)
    return expand(state.x)


def fits(label, observations, log, shapes=START_SHAPES, weights=WEIGHTS, warm=None):
    residual = objective(observations, weights)
    starts = [initial_guess(observations, shape) for shape in shapes]
    if warm is not None:
        starts.insert(0, warm)
    begin_search = perf_counter()
    starts.append(global_start(residual, observations))
    search_seconds = perf_counter() - begin_search
    results = []
    for index, start in enumerate(starts):
        begin = perf_counter()
        result = least_squares(residual, start, bounds=(LOWER, UPPER), max_nfev=260,
                               ftol=2e-8, xtol=2e-8, gtol=2e-8)
        singular = np.linalg.svd(result.jac, compute_uv=False)
        log.append(dict(fit=label, start=index, **coefficients(result.x), loss=float(2 * result.cost),
                        initial_ln_k_1100=float(start[0]), initial_n=float(10 * start[1]),
                        initial_Ea_J_mol=float(start[2] * E_SCALE * R), nfev=int(result.nfev),
                        status=int(result.status), seconds=perf_counter() - begin,
                        global_search_s=search_seconds if index == len(starts) - 1 else 0.,
                        active_log_k=int(result.active_mask[0]), active_n=int(result.active_mask[1]),
                        active_Ea=int(result.active_mask[2]),
                        jacobian_rank=int(np.sum(singular / singular[0] > 1e-8)),
                        singular_max=float(singular[0]), singular_mid=float(singular[1]),
                        singular_min=float(singular[-1]), condition=float(singular[0] / max(singular[-1], 1e-300))))
        results.append(result)
    return min(results, key=lambda fit: fit.cost)


def profile_energy(label, observations, best, output):
    residual = objective(observations)
    range_kj = np.unique(np.r_[np.arange(0, 1401, 100), (1 + np.array([-.2, -.1, -.03, 0., .03, .1, .2]))
                              * coefficients(best.x)['Ea_J_mol'] / 1000])
    for energy in range_kj:
        e = energy * 1000 / (R * E_SCALE)
        if e > UPPER[2]:
            continue
        def fixed(p):
            return residual(np.r_[p, e])
        starts = [initial_guess(observations, (best.x[1], e))[:2], best.x[:2],
                  global_start(residual, observations, e)[:2]]
        results = [least_squares(fixed, start, bounds=(LOWER[:2], UPPER[:2]), max_nfev=200) for start in starts]
        optimum = min(results, key=lambda fit: fit.cost)
        output.append(dict(fit=label, **coefficients(np.r_[optimum.x, e]), loss=float(2 * optimum.cost),
                           loss_ratio=float(optimum.cost / max(best.cost, 1e-300))))


def compress_curve(raw, names):
    values = [raw[:, 3 + names.index(name)] if name in names else np.zeros(len(raw)) for name in SPECIES]
    return np.column_stack((raw[:, :2], *values))


def synthetic(model, log):
    truth = np.array([5.0, .12, 1.5])
    geometry = Isochore(model, 1120., [12., 6.5, .2, 15.])
    fine = Isochore(model, 1120., geometry.c0, grid_size=11201)
    clock = fine.clock(truth)
    end = 1e-3
    time = np.unique(np.r_[0., np.geomspace(1e-13, end, 10001), clock[(clock > 0) & (clock < end)]])
    temp, concentrations = fine.profile(clock, time)
    obs = Observation(dict(experiment_id='synthetic'), geometry, np.column_stack((time, temp, concentrations)))
    fit = fits('synthetic', [obs], log)
    expected, recovered = coefficients(truth), coefficients(fit.x)
    if np.max(abs(fit.x - truth)) > .003:
        raise RuntimeError(f'Synthetic recovery failed: {expected} vs {recovered}')
    return dict(expected=expected, recovered=recovered, loss=float(2 * fit.cost), **geometry.conservation())


def result_row(source, obs, fit):
    return dict(source=source, experiment_id=obs.case['experiment_id'], cohort=obs.case.get('cohort', 'train'),
                **obs.case.get('parameters', {}), **obs.scores(fit.x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    source, output = args.source, args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = read_json(source / 'plan.json')
    _, pinned = frozen_paths()
    thermo = load_yaml(pinned['species'])['species']
    local_thermo = Path('data/species.yaml')
    nitrogen = next(item for item in load_yaml(local_thermo)['species'] if item['name'] == 'N2')
    model = GlobalReaction([*thermo, nitrogen])
    log, profiles, scores, conservation, timers = [], [], [], [], []
    synthetic_result = synthetic(model, log)
    print('Synthetic recovery completed', flush=True)
    train = []
    with np.load(source / 'datasets/D4.npz', allow_pickle=False) as train_data:
        chosen = spread_indices(train_data['initial'], 12)
        for index in chosen:
            temperature = train_data['temperature_K'][index]
            concentrations = train_data['concentrations'][index]
            raw = np.column_stack((train_data['time_s'][index], temperature,
                                   train_data['pressure_Pa'][index], concentrations))
            curve = compress_curve(raw, list(train_data['species']))
            case = plan['training']['D4'][index]
            geometry = Isochore(model, curve[0, 1], curve[0, 2:])
            train.append(Observation(case, geometry, curve))

    official_fits = {}
    for obs in train:
        identifier = obs.case['experiment_id']
        result = fits(f'detailed_{identifier}', [obs], log)
        official_fits[identifier] = result
        scores.append(result_row('individual_fit_detailed', obs, result))
    joined = fits('joint_detailed', train, log)
    print(f'Detailed fits completed for training IDs {chosen}', flush=True)
    for obs in train:
        scores.append(result_row('joint_training_detailed', obs, joined))
    profile_energy(f'detailed_{chosen[0]}', train[:1], official_fits[chosen[0]], profiles)
    profile_energy('joint_detailed', train, joined, profiles)
    sensitivity = []
    for dropped in (0, 1, 2):
        block = [obs for i, obs in enumerate(train) if i != dropped]
        label = f'without_{chosen[dropped]}'
        fit = fits(label, block, log, shapes=[(0., 1.5)], warm=joined.x)
        sensitivity.append((label, fit))
    for label, weights in [('half_timing_weight', (1., 1., .5, .5)), ('double_timing_weight', (1., 1., 2., 2.))]:
        fit = fits(label, train, log, shapes=[(0., 1.5)], weights=weights, warm=joined.x)
        sensitivity.append((label, fit))

    surrogate = FrozenSurrogate()
    phase_path = source / 'models/phase_D4_gp.joblib'
    phase = joblib.load(phase_path)['estimator']
    surrogate_observations = []
    for obs in train:
        start = perf_counter()
        landmark = float(predict_time(phase, inputs([obs.case]) / FEATURE_SCALE)[0])
        curve, _ = staged_surrogate(surrogate, obs.case, landmark)
        curve = compress_curve(curve, surrogate.thermo.names)
        approximate = Observation(obs.case, obs.geometry, curve)
        timers.append(dict(experiment_id=obs.case['experiment_id'], surrogate_preparation_s=perf_counter() - start,
                           phase_rel_to_detailed_pct=float(100 * (approximate.events[1] / obs.events[1] - 1)),
                           ignition_rel_to_detailed_pct=float(100 * (approximate.events[0] / obs.events[0] - 1))))
        surrogate_observations.append(approximate)
    surrogate_fit = fits('joint_surrogate_diagnostic', surrogate_observations, log)
    for obs, approximate in zip(train, surrogate_observations):
        scores.extend([result_row('joint_surrogate_on_surrogate', approximate, surrogate_fit),
                       result_row('joint_surrogate_on_detailed_train', obs, surrogate_fit)])
    print('Surrogate diagnostic completed. Scoring against independent CHEMAR profiles.', flush=True)

    for case, raw in zip(plan['reference'], read_references(source, plan['reference'])):
        curve = compress_curve(raw, surrogate.thermo.names)
        geometry = Isochore(model, curve[0, 1], curve[0, 2:])
        obs = Observation(case, geometry, curve)
        variants = [('joint_detailed', joined), ('joint_surrogate_diagnostic', surrogate_fit), *sensitivity]
        variants.extend((f'transfer_{identifier}', fit) for identifier, fit in official_fits.items())
        scores.extend(result_row(label, obs, fit) for label, fit in variants)
        conservation.append(dict(experiment_id=case['experiment_id'], **geometry.conservation()))
    conservation.extend(dict(experiment_id=f'train_{obs.case["experiment_id"]}', **obs.geometry.conservation()) for obs in train)
    conservation.append(dict(experiment_id='synthetic', **{key:synthetic_result[key] for key in
                              ('mass_rel', 'atoms_rel', 'energy_rel', 'minimum_C')}))
    for row in conservation:
        if row['mass_rel'] > 1e-12 or row['atoms_rel'] > 1e-12 or row['energy_rel'] > 1e-7 or row['minimum_C'] < -1e-12:
            raise RuntimeError(f'Conservation check failed: {row}')
    for name, records in [('multistart', log), ('energy_profiles', profiles), ('case_errors', scores),
                          ('conservation', conservation), ('surrogate_inputs', timers)]:
        write_csv(output / f'{name}.csv', records)
    atomic_json(output / 'coefficients.json', dict(orders=dict(zip(SPECIES[:2], (1, 1))),
                joint=coefficients(joined.x), joint_surrogate_only=coefficients(surrogate_fit.x),
                individual={str(key):coefficients(fit.x) for key, fit in official_fits.items()},
                sensitivity={label:coefficients(fit.x) for label, fit in sensitivity}, synthetic=synthetic_result,
                train_ids=chosen, test_ids=[case['experiment_id'] for case in plan['reference']],
                plan_sha256=sha256(source / 'plan.json'), phase_model_sha256=sha256(phase_path),
                nitrogen_thermo=nitrogen))


if __name__ == '__main__':
    main()
