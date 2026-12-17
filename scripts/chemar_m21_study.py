"""Select compact M2.1 geometry on 12 traces, then predict its nodes from D4."""

import argparse
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import joblib
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.signal import find_peaks
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from chemar_m2 import M2Phase, M2Thermo, SPECIES
from chemar_m21 import M21Phase, invert_segment, project_nodes
from chemar_m2_study import (OUTPUT as M2_OUTPUT, ARRHENIUS_SOURCE, SOURCE, TRAIN_IDS, PHASE_POINTS,
                             CONC_FLOOR, PRESSURE_FLOOR, GATE_PCT, FIELDS, MAJOR, RADICALS,
                             chemistry, phase_metrics, species_matrix)
from chemar_independent_evaluate import FrozenSurrogate, interpolate, write_csv
from chemar_independent_reference import frozen_paths
from chemar_learning_study import FEATURE_SCALE, initial_sample
from chemar_precision_study import read_references
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from pilot_heat_release_fit import first_passage, inputs


OUTPUT = Path('output/dataset_chemar_m21_v1')
CANDIDATES = np.array([.06, .12, .18, .24, .30, .38, .46, .54, .62, .70, .78, .86, .92, .96])
RADICAL_FEATURES = SPECIES[:6]
PEAK_PROMINENCE_FRACTION = .01


def metadata(case, split):
    return dict(split=split, cohort=case.get('cohort', 'train'), experiment_id=case['experiment_id'], **case['parameters'])


def phase_features(cases):
    return inputs(cases) / FEATURE_SCALE


def initial_phase(model, thermo, case):
    row = initial_sample(model, case)[0]
    c0 = species_matrix(row[None, 3:], model.thermo.names, SPECIES)[0]
    return M2Phase(thermo, row[1], c0)


def reference_nodes(raw, names, base, fractions):
    temperature = base.t0 + fractions * (base.end_temperature - base.t0)
    times = first_passage(raw, temperature)
    return species_matrix(interpolate(raw, times)[:, 3:], names, SPECIES)


class Comparison:
    def __init__(self, raw, names, base, upper=None):
        self.base = base
        limit = min(float(np.max(raw[:, 1])), base.end_temperature) if upper is None else upper
        self.temperature = np.linspace(raw[0, 1], limit, PHASE_POINTS)
        self.u = base.thermo.energies(self.temperature)
        time = first_passage(raw, self.temperature)
        r = interpolate(raw, time)
        self.target = chemistry(r[:, 2], r[:, 3:], names)
        full = chemistry(raw[:, 2], raw[:, 3:], names)
        self.scale = np.maximum(full.max(axis=0), [PRESSURE_FLOOR, *([CONC_FLOOR] * len(SPECIES))])
        keep = (raw[:, 0] <= time[-1]) & (raw[:, 1] >= self.temperature[0]) & (raw[:, 1] <= limit)
        self.native_c = np.vstack((full[keep], self.target[-1]))
        self.native_t = np.r_[raw[keep, 1], limit]

    def evaluate(self, model):
        if isinstance(model, M21Phase):
            pressure, concentrations = model.at_temperature(self.temperature, self.u)
        else:
            pressure, concentrations = model.at_temperature(self.temperature)
        return chemistry(pressure, concentrations, SPECIES)

    def compare(self, name, phase, values, meta):
        phase_rows = phase_metrics(name, values, self.target, self.scale,
                                   dict(**meta, T_start_K=float(self.temperature[0]), T_end_K=float(self.temperature[-1]),
                                        points=len(self.temperature)))
        if isinstance(phase, M21Phase):
            keep = (phase.temperature_nodes > self.temperature[0]) & (phase.temperature_nodes < self.temperature[-1])
            peak_t = np.r_[self.temperature[0], phase.temperature_nodes[keep], self.temperature[-1]]
            concentrations = phase.at_temperature(peak_t)[1]
        else:
            peak_t = self.temperature[[0, -1]]
            concentrations = values[[0, -1], 1:]
        peaks = []
        for radical in RADICALS:
            j, k = SPECIES.index(radical), FIELDS.index(radical)
            i, p = np.argmax(self.native_c[:, k]), np.argmax(concentrations[:, j])
            ref, prediction = self.native_c[i, k], concentrations[p, j]
            prominence = PEAK_PROMINENCE_FRACTION * self.scale[k]
            ref_local, _ = find_peaks(self.target[:, k], prominence=prominence)
            fit_local, _ = find_peaks(values[:, k], prominence=prominence)
            peaks.append(dict(**meta, model=name, species=radical, reference_C=float(ref), predicted_C=float(prediction),
                              reference_T_K=float(self.native_t[i]), prediction_T_K=None if prediction < CONC_FLOOR else float(peak_t[p]),
                              reference_interior=bool(self.temperature[0] < self.native_t[i] < self.temperature[-1]),
                              prediction_interior=bool(0 < p < len(peak_t) - 1),
                              reference_local_peaks=len(ref_local), prediction_local_peaks=len(fit_local),
                              amplitude_error_pct=float(100 * (prediction - ref) / self.scale[k])))
        return phase_rows, peaks


def candidate_segments(raw, names, base, comparison):
    fractions = np.r_[0., CANDIDATES, 1.]
    temperature = base.t0 + fractions * (base.end_temperature - base.t0)
    prior = reference_nodes(raw, names, base, CANDIDATES)
    nodes = np.vstack((base.c0, project_nodes(base, temperature[1:-1], prior), base.equilibrium))
    result = {}
    for i, left in enumerate(temperature[:-1]):
        for j in range(i + 1, len(temperature)):
            right = temperature[j]
            upper = comparison.temperature <= right if j == len(temperature) - 1 else comparison.temperature < right
            pick = (comparison.temperature >= left - (1e-10 if i == 0 else 0.)) & upper
            _, c = invert_segment(comparison.temperature[pick], comparison.u[pick], base.energy, nodes[i], nodes[j])
            error = np.abs(c[:, :3] - comparison.target[pick, 1:4])
            result[i, j] = 100 * error.sum(axis=0) / (PHASE_POINTS * comparison.scale[1:4])
    return result


def select_geometry(segments):
    trial_rows, choices = [], {}
    for n in (1, 2, 4):
        trials = []
        for indexes in combinations(range(1, len(CANDIDATES) + 1), n):
            points = (0, *indexes, len(CANDIDATES) + 1)
            edges = list(zip(points[:-1], points[1:]))
            by_case = np.array([sum(case[edge] for edge in edges) for case in segments])
            median = np.median(by_case, axis=0)
            fractions = CANDIDATES[np.asarray(indexes) - 1].tolist()
            trial = dict(n=n, fractions=';'.join(f'{x:g}' for x in fractions), **dict(zip(MAJOR, median.tolist())),
                         max_major_median=float(median.max()), mean_major_median=float(median.mean()))
            trials.append((trial, fractions))
        best, fractions = min(trials, key=lambda pair:(pair[0]['max_major_median'], pair[0]['mean_major_median']))
        choices[n] = dict(fractions=fractions, medians={s:best[s] for s in MAJOR}, passed=best['max_major_median'] <= GATE_PCT)
        trial_rows.extend(dict(**trial, selected=trial is best) for trial, _ in trials)
    return choices, trial_rows


def prior_predict(fitted, cases, bases, fractions):
    values = np.exp(fitted.predict(phase_features(cases))).reshape(len(cases), len(fractions), len(RADICAL_FEATURES))
    scale = np.array([(base.c0 @ base.thermo.atoms[:,:2]).sum() for base in bases])
    return np.concatenate((values * scale[:, None, None], np.zeros((*values.shape[:2], 1))), axis=-1)


def train_predictor(cases, bases, raw_curves, names, fractions, boundary):
    targets, phase_ref = [], []
    for case, base, raw in zip(cases, bases, raw_curves):
        t = base.t0 + fractions * (base.end_temperature - base.t0)
        c = project_nodes(base, t, reference_nodes(raw, names, base, fractions))
        size = (base.c0 @ base.thermo.atoms[:, :2]).sum()
        targets.append(np.log(np.maximum(c[:, :6] / size, 1e-14)).ravel())
        phase_ref.append(Comparison(raw, names, base))
    y = np.stack(targets)
    x = phase_features(cases)
    configs = [(f'polynomial_{degree}_{a:g}', lambda degree=degree, a=a:make_pipeline(
                  PolynomialFeatures(degree), Ridge(alpha=a))) for degree in (2, 3, 4) for a in (1e-7, 1e-4)]
    configs += [(f'rbf_{kernel}_{scale:g}_{a:g}', lambda kernel=kernel, scale=scale, a=a:dict(
                  kernel=kernel, epsilon=scale, smoothing=a, degree=1)) for kernel, scale in (
                      ('thin_plate_spline', 1.), ('gaussian', .4), ('gaussian', .8)) for a in (1e-9, 1e-5)]

    def fit(build, selected):
        estimator = build()
        if isinstance(estimator, dict):
            return RBFEstimator(RBFInterpolator(x[selected], y[selected], **estimator))
        return estimator.fit(x[selected], y[selected])

    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=2901).split(x, boundary))
    trials = []
    for key, build in configs:
        errors = np.empty((len(x), len(MAJOR)))
        for train_idx, cv_idx in folds:
            fitted = fit(build, train_idx)
            predicted_bases = [bases[i] for i in cv_idx]
            priors = prior_predict(fitted, [cases[i] for i in cv_idx], predicted_bases, fractions)
            for i, prior in zip(cv_idx, priors):
                phase = M21Phase(bases[i], fractions, prior)
                ref = phase_ref[i]
                value = ref.evaluate(phase)
                errors[i] = 100 * np.mean(abs(value[:, 1:4] - ref.target[:, 1:4]), axis=0) / ref.scale[1:4]
        medians = [np.median(errors[pick], axis=0) for pick in (~boundary, boundary)]
        trials.append((dict(method=key, **{f'{group}_{s}':float(v) for group, m in zip(('interior', 'boundary'), medians)
                                          for s, v in zip(MAJOR, m)}, score=float(np.max(np.mean(medians, axis=0)))), build))
    selected, build = min(trials, key=lambda pair:pair[0]['score'])
    return fit(build, np.arange(len(cases))), [dict(**trial, selected=trial is selected) for trial, _ in trials]


class RBFEstimator:
    def __init__(self, estimator):
        self.estimator = estimator

    def predict(self, inputs):
        return self.estimator(inputs)


def predict_phase(bundle, model, thermo, case):
    base = initial_phase(model, thermo, case)
    fractions = np.asarray(bundle['fractions'])
    estimator = bundle['estimator']
    if bundle['is_rbf']:
        estimator = RBFEstimator(estimator)
    prior = prior_predict(estimator, [case], [base], fractions)[0]
    return M21Phase(base, fractions, prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-only', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'figures').mkdir(exist_ok=True)
    model = FrozenSurrogate()
    names = model.thermo.names
    _, pinned = frozen_paths()
    plan = read_json(SOURCE / 'plan.json')
    definitions = [*load_yaml(pinned['species'])['species'], read_json(ARRHENIUS_SOURCE / 'coefficients.json')['nitrogen_thermo']]
    thermo = M2Thermo(definitions)
    training = plan['training']['D4']
    train_path = SOURCE / 'datasets/D4.npz'
    with np.load(train_path, allow_pickle=False) as d:
        if list(d['species']) != names:
            raise ValueError('D4 and CHEMAR species order differ')
        raw_training = [np.column_stack((t, T, p, c)) for t, T, p, c in
                        zip(d['time_s'], d['temperature_K'], d['pressure_Pa'], d['concentrations'])]
    selected = [(training[i], raw_training[i], initial_phase(model, thermo, training[i])) for i in TRAIN_IDS]
    comparisons = [Comparison(raw, names, base) for _, raw, base in selected]
    segments = [candidate_segments(raw, names, base, comparison) for (_, raw, base), comparison in zip(selected, comparisons)]
    choices, trials = select_geometry(segments)
    passed = [n for n, result in choices.items() if result['passed']]
    n = min(passed) if passed else None
    write_csv(OUTPUT / 'geometry_search.csv', trials)
    atomic_json(OUTPUT / 'selection.json', dict(geometry=choices, chosen_n=n, gate_pct=GATE_PCT, training_ids=TRAIN_IDS))
    print('Diagnostic geometry selected', n, choices, flush=True)
    phase_rows, peak_rows, audits, cost, nodes = [], [], [], [], []
    examples = {}

    def add(name, model_phase, comparison, meta, values=None):
        if values is None:
            values = comparison.evaluate(model_phase)
        errors, peaks = comparison.compare(name, model_phase, values, meta)
        phase_rows.extend(errors)
        peak_rows.extend(peaks)
        if isinstance(model_phase, M21Phase):
            audits.append(dict(**meta, model=name, **model_phase.audit()))
            for q, temperature, c in zip(model_phase.q_nodes, model_phase.temperature_nodes, model_phase.nodes):
                nodes.append(dict(**meta, model=name, q=float(q), T_K=float(temperature), **dict(zip(SPECIES, c.tolist()))))
        return values

    for (case, raw, base), comparison in zip(selected, comparisons):
        meta = metadata(case, 'train_diagnostic')
        diagnostic = [comparison.target, add('M2', base, comparison, meta)]
        for count, configuration in choices.items():
            f = np.asarray(configuration['fractions'])
            prior = reference_nodes(raw, names, base, f)
            diagnostic.append(add(f'M2.1_{count}_diagnostic', M21Phase(base, f, prior), comparison, meta))
        if case['experiment_id'] == TRAIN_IDS[0]:
            examples['T_diagnostic'] = comparison.temperature
            examples['C_diagnostic'] = np.stack(diagnostic)
    if n is not None and not args.diagnostic_only:
        fractions = np.asarray(choices[n]['fractions'])
        train_bases = [initial_phase(model, thermo, case) for case in training]
        boundary = np.array([r['original_group'] == 'boundary_train' for r in plan['train_sources']])
        estimator, cv = train_predictor(training, train_bases, raw_training, names, fractions, boundary)
        write_csv(OUTPUT / 'predictor_cv.csv', cv)
        rbf = isinstance(estimator, RBFEstimator)
        bundle = dict(estimator=estimator.estimator if rbf else estimator, is_rbf=rbf, fractions=fractions,
                      data_sha256=sha256(train_path), thermo_sha256=sha256(pinned['species']))
        joblib.dump(bundle, OUTPUT / 'predictor.joblib', compress=3)
        print('Predictor frozen before scoring holdout', next(r['method'] for r in cv if r['selected']), flush=True)
        cases = plan['reference']
        bases, uv_times, predicted, predictor_times = [], [], [], []
        for case in cases:
            begin = perf_counter()
            base = initial_phase(model, thermo, case)
            uv_times.append(perf_counter() - begin)
            begin = perf_counter()
            prior = prior_predict(estimator, [case], [base], fractions)[0]
            phase = M21Phase(base, fractions, prior)
            predictor_times.append(perf_counter() - begin)
            bases.append(base)
            predicted.append(phase)
        # Holdout trajectories are read only after all predicted compositions exist.
        references = read_references(SOURCE, cases)
        controls = read_json(M2_OUTPUT / 'protocol.json')['controls']
        for case, base, phase, raw, uv_seconds, prediction_seconds in zip(cases, bases, predicted, references, uv_times, predictor_times):
            ref = Comparison(raw, names, base)
            meta = metadata(case, 'test')
            samples, times = [], []
            for phase_model, label in ((base, 'M2'), (phase, 'M2.1_prediction')):
                elapsed = []
                for _ in range(5):
                    begin = perf_counter()
                    p, c = phase_model.at_temperature(ref.temperature)
                    elapsed.append(perf_counter() - begin)
                values = chemistry(p, c, SPECIES)
                samples.append(add(label, phase_model, ref, meta, values=values))
                seconds = uv_seconds + (0. if label == 'M2' else prediction_seconds)
                times.append(dict(**meta, model=label, equilibrium_s=uv_seconds,
                                  predictor_and_projection_s=seconds - uv_seconds, phase_513_s=float(np.median(elapsed)),
                                  total_s=seconds + float(np.median(elapsed))))
            cost.extend(times)
            identifier = case['experiment_id']
            if identifier in controls:
                examples[f'T_{identifier}'] = ref.temperature
                examples[f'C_{identifier}'] = np.stack([ref.target, *samples])
                examples[f'node_T_{identifier}'] = phase.temperature_nodes
                examples[f'node_C_{identifier}'] = phase.nodes
        # Exercise the same projection and segment audit with positive inert nitrogen.
        inert = M2Phase(thermo, 1120., np.array([12., 6.5, .2, 0., 0., 0., 15.]))
        t = inert.t0 + fractions * (inert.end_temperature - inert.t0)
        prior = inert.at_temperature(t)[1]
        prior[:, 3:6] *= 1.02
        audits.append(dict(split='verification', cohort='inert_N2', experiment_id='synthetic_N2', temperature_K=inert.t0,
                           density_kg_m3=float(inert.c0 @ thermo.masses), equivalence_ratio=12 / 13,
                           model='M2.1_inert_check', **M21Phase(inert, fractions, prior).audit()))
    np.savez_compressed(OUTPUT / 'control_curves.npz', **examples)
    for filename, values in [('phase_errors', phase_rows), ('radical_peaks', peak_rows), ('conservation', audits),
                             ('time_cost', cost), ('nodes', nodes)]:
        if values:
            write_csv(OUTPUT / f'{filename}.csv', values)
    atomic_json(OUTPUT / 'protocol.json', dict(source={'D4':sha256(train_path), 'plan':sha256(SOURCE / 'plan.json'),
                'thermo':sha256(pinned['species']), 'model':sha256(Path(__file__).with_name('chemar_m21.py')),
                'study':sha256(Path(__file__))}, candidates=CANDIDATES.tolist(), gate_pct=GATE_PCT,
                phase_points=PHASE_POINTS, concentration_floor_mol_m3=CONC_FLOOR, pressure_floor_Pa=PRESSURE_FLOOR,
                local_peak_prominence_fraction=PEAK_PROMINENCE_FRACTION,
                diagnostic_states=list(TRAIN_IDS), predictor_training_size=200 if n is not None and not args.diagnostic_only else 0,
                holdout_count=len(plan['reference']), controls=read_json(M2_OUTPUT / 'protocol.json')['controls']))


if __name__ == '__main__':
    main()
