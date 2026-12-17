"""Evaluate M2's phase geometry before opening the Arrhenius identification gate."""

import hashlib
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from chemar_independent_evaluate import FrozenSurrogate, interpolate, write_csv
from chemar_independent_reference import frozen_paths
from chemar_arrhenius_study import OUTPUT as ARRHENIUS_SOURCE, SOURCE
from chemar_reversible_study import ReversibleReaction, event_time
from chemar_global_reaction import E_SCALE, N_SCALE, R, SPECIES as M01_SPECIES, STOICH, GlobalReaction, Isochore
from chemar_m2 import LIMITS, SPECIES, M2Thermo, M2Phase
from chemar_precision_study import read_references
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256
from pilot_heat_release_fit import first_passage


OUTPUT = Path('output/dataset_chemar_m2_arrhenius_v1')
PHASE_SOURCE = Path('output/dataset_chemar_radical_phase_v1/phase_model.joblib')
TRAIN_IDS = (105, 172, 92, 83, 192, 133, 195, 188, 191, 147, 184, 162)
MAJOR = SPECIES[:3]
RADICALS = ('H', 'O', 'OH')
FIELDS = ('pressure_Pa', *SPECIES)
CONC_FLOOR = 1e-8
PRESSURE_FLOOR = 1.
GATE_PCT = 5.
PHASE_POINTS = 513
FRONT_Q = np.linspace(.03, .97, 49)


def species_matrix(values, from_names, to_names):
    return np.column_stack([values[:, from_names.index(name)] if name in from_names else np.zeros(len(values))
                            for name in to_names])


def chemistry(pressure, concentrations, names):
    return np.column_stack((pressure, species_matrix(concentrations, names, SPECIES)))


def isochoric_stoichiometry(geometry, temperature):
    energy = geometry.model.energies(temperature)
    extent = (geometry.initial_energy - energy @ geometry.c0) / (energy @ STOICH)
    if np.any((extent < -1e-10) | (extent > geometry.valid_extent + 1e-10)):
        raise ValueError('An M0/M1 comparison point is outside the phase interval')
    c = geometry.composition(np.clip(extent, 0., geometry.valid_extent))
    return chemistry(R * temperature * c.sum(axis=1), c, M01_SPECIES)


def grouped(rows, field, value):
    return [row for row in rows if row[field] == value]


def describe(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return dict(n=0, median=None, mean=None, p95=None, max=None)
    return dict(n=len(values), median=float(np.median(values)), mean=float(values.mean()),
                p95=float(np.percentile(values, 95)), max=float(values.max()))


def phase_metrics(model, values, target, scale, metadata):
    error = values - target
    absolute = abs(error)
    mae = absolute.mean(axis=0)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    maximum = absolute.max(axis=0)
    return [dict(**metadata, model=model, quantity=name, norm_scale=float(scale[j]), mae=float(mae[j]),
                 rmse=float(rmse[j]), max_ae=float(maximum[j]), nmae_pct=float(100 * mae[j] / scale[j]),
                 nrmse_pct=float(100 * rmse[j] / scale[j]), max_normalized_ae_pct=float(100 * maximum[j] / scale[j]),
                 signed_mean_bias=float(error[:, j].mean())) for j, name in enumerate(FIELDS)]


def endpoint(model, temperature, concentrations, names, target, metadata, endpoint_type):
    c = species_matrix(np.asarray(concentrations)[None, :], names, SPECIES)[0]
    pressure = float(R * temperature * c.sum()) if temperature is not None else None
    current = dict(T_K=temperature, pressure_Pa=pressure, **dict(zip(SPECIES, c)))
    return [dict(**metadata, model=model, endpoint_type=endpoint_type, quantity=key,
                 prediction=None if value is None else float(value), reference=float(target[key]),
                 signed_error=None if value is None else float(value - target[key])) for key, value in current.items()]


def dynamic_values(old, clock, times, reversible=None):
    if reversible is not None:
        temperature, c = reversible.profile(clock, times)
        valid = np.ones(len(times), dtype=bool)
    else:
        temperature, c = old.profile(clock, times)
        valid = times <= clock[-1] if old.truncated else np.ones(len(times), dtype=bool)
    pressure = R * temperature * c.sum(axis=1)
    values = np.column_stack((temperature, chemistry(pressure, c, M01_SPECIES)))
    values[~valid] = np.nan
    return values, valid


def dynamic_metrics(name, fn, target, old, clock, reversible, threshold_times, thresholds, metadata):
    front = target[:-1]
    predicted, valid = fn(front[:, 0])
    end, end_valid = fn(target[-1:, 0])
    if reversible is None:
        z, limit = old.z, old.limit
    else:
        z, limit = reversible.z, reversible.equilibrium_extent
    delays = [event_time(old, z, clock, limit, t) for t in thresholds]
    row = dict(**metadata, model=name, front_valid=bool(valid.all()), terminal_valid=bool(end_valid[0]),
               out_of_thermo_at_1ms=bool(not end_valid[0]), unreachable_thresholds=sum(t is None for t in delays),
               thermo_or_phase_status='computed', t03_error_ns=None, ignition_error_ns=None,
               terminal_T_error_K=None if not end_valid[0] else float(abs(end[0, 0] - target[-1, 1])))
    for field, t, reference in zip(('t03_error_ns', 'ignition_error_ns'), delays, threshold_times):
        if t is not None:
            row[field] = float(1e9 * abs(t - reference))
    for i, field in enumerate(('T_K', *FIELDS)):
        row[f'front_{field}_mae'] = float(np.mean(abs(predicted[:, i] - front[:, i + 1]))) if valid.all() else None
    return row


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'figures').mkdir(exist_ok=True)
    _, thermo_paths = frozen_paths()
    species_path = thermo_paths['species']
    old_path = ARRHENIUS_SOURCE / 'coefficients.json'
    old_fit = read_json(old_path)
    if tuple(old_fit['train_ids']) != TRAIN_IDS or old_fit['plan_sha256'] != sha256(SOURCE / 'plan.json'):
        raise ValueError('The M0/M1 inputs and M2 state design must be identical')
    plan = read_json(SOURCE / 'plan.json')
    definitions = [*load_yaml(species_path)['species'], old_fit['nitrogen_thermo']]
    m2_thermo = M2Thermo(definitions)
    old_thermo = GlobalReaction(definitions)
    frozen = FrozenSurrogate()
    names = frozen.thermo.names
    train_cases = [plan['training']['D4'][i] for i in TRAIN_IDS]
    test_cases = plan['reference']
    source_path = SOURCE / 'datasets/D4.npz'
    with np.load(source_path, allow_pickle=False) as data:
        if list(data['species']) != names:
            raise ValueError('D4 and CHEMAR species order differ')
        train_curves = [np.column_stack((data['time_s'][i], data['temperature_K'][i], data['pressure_Pa'][i],
                                        data['concentrations'][i])) for i in TRAIN_IDS]
    references = read_references(SOURCE, test_cases)
    # Representative controls were chosen from the state geometry before evaluating errors.
    initial = np.array([[case['parameters'][key] for key in ('temperature_K', 'density_kg_m3', 'equivalence_ratio')]
                        for case in test_cases])
    locations = (initial - initial.min(axis=0)) / np.ptp(initial, axis=0)
    edge = np.array([case['cohort'] == 'boundary' for case in test_cases])
    norm = np.linalg.norm(locations - .5, axis=1)
    controls = [plan['benchmark_ids'][0], test_cases[int(np.argmin(np.where(edge, np.inf, norm)))]['experiment_id'],
                test_cases[int(np.argmax(np.where(edge, norm, -np.inf)))]['experiment_id']]
    control_ids = set(controls)
    equilibrium_out, phase_out, conservation, peaks, numeric_time, legacy_dynamics = [], [], [], [], [], []
    examples = {}
    fixed = old_fit['joint']
    parameters = np.array([fixed['ln_k_1100'], fixed['n'] / N_SCALE, fixed['Ea_J_mol'] / (R * E_SCALE)])
    for split, cases, curves in [('train', train_cases, train_curves), ('test', test_cases, references)]:
        for case, raw in zip(cases, curves):
            i = case['experiment_id']
            meta = dict(split=split, cohort=case.get('cohort', 'train'), experiment_id=i, **case['parameters'])
            t0 = raw[0, 1]
            start = perf_counter()
            old = Isochore(old_thermo, t0, species_matrix(raw[:1, 3:], names, M01_SPECIES)[0])
            prep_m0 = perf_counter() - start
            start = perf_counter()
            m1 = ReversibleReaction(old)
            prep_m1 = prep_m0 + perf_counter() - start
            start = perf_counter()
            m2 = M2Phase(m2_thermo, t0, species_matrix(raw[:1, 3:], names, SPECIES)[0])
            prep_m2 = perf_counter() - start
            state_at_end = chemistry(raw[-1:, 2], raw[-1:, 3:], names)[0]
            endpoint_ref = dict(T_K=float(raw[-1, 1]), **dict(zip(FIELDS, state_at_end)))
            equilibrium_out.extend(endpoint('M0', None if old.truncated else old.end_temperature,
                                            old.composition(old.limit), M01_SPECIES, endpoint_ref, meta,
                                            'complete_conversion_temperature_above_6000_K' if old.truncated else 'complete_conversion'))
            equilibrium_out.extend(endpoint('M1', m1.equilibrium_temperature, m1.equilibrium_c, M01_SPECIES,
                                            endpoint_ref, meta, 'restricted_UV'))
            equilibrium_out.extend(endpoint('M2', m2.end_temperature, m2.equilibrium, SPECIES, endpoint_ref, meta, 'restricted_UV'))
            conservation.append(dict(**meta, **m2.audit(PHASE_POINTS)))
            top = min(float(np.max(raw[:, 1])), old.end_temperature, m1.equilibrium_temperature, m2.end_temperature)
            phase_t = np.linspace(t0, top, PHASE_POINTS)
            passage = first_passage(raw, phase_t)
            observed = interpolate(raw, passage)
            target = chemistry(observed[:, 2], observed[:, 3:], names)
            full_native = chemistry(raw[:, 2], raw[:, 3:], names)
            scale = np.maximum(full_native.max(axis=0), [PRESSURE_FLOOR, *([CONC_FLOOR] * len(SPECIES))])
            native_in_range = (raw[:, 0] <= passage[-1]) & (raw[:, 1] >= t0) & (raw[:, 1] <= top)
            native_t = np.r_[raw[native_in_range, 1], top]
            native_c = np.vstack((full_native[native_in_range], target[-1]))
            phase = {}
            for name, prep in [('M0', prep_m0), ('M1', prep_m1), ('M2', prep_m2)]:
                begin = perf_counter()
                if name == 'M2':
                    p, c = m2.at_temperature(phase_t)
                    values = chemistry(p, c, SPECIES)
                else:
                    values = isochoric_stoichiometry(old, phase_t)
                numeric_time.append(dict(**meta, model=name, preparation_s=prep, evaluation_s=perf_counter() - begin,
                                         evaluation_points=PHASE_POINTS))
                phase[name] = values
                ext = dict(**meta, T_start_K=t0, T_end_K=top, points=PHASE_POINTS)
                phase_out.extend(phase_metrics(name, values, target, scale, ext))
                for radical in RADICALS:
                    j = FIELDS.index(radical)
                    index = int(np.argmax(native_c[:, j]))
                    peak = float(native_c[index, j])
                    model_peak_index = int(np.argmax(values[:, j]))
                    predicted = float(values[model_peak_index, j])
                    peaks.append(dict(**meta, model=name, species=radical, reference_peak_C_mol_m3=peak,
                                      reference_peak_T_K=float(native_t[index]), reference_peak_interior=t0 < native_t[index] < top,
                                      model_peak_C_mol_m3=predicted, model_peak_T_K=None if predicted < CONC_FLOOR else float(phase_t[model_peak_index]),
                                      signed_peak_error_mol_m3=predicted - peak, signed_peak_error_pct=100 * (predicted - peak) / scale[j]))
            if split == 'test':
                rise = raw[-1, 1] - t0
                milestones = t0 + np.array([.03 * rise, 400.])
                t_marks = first_passage(raw, milestones)
                front_time = first_passage(raw, t0 + FRONT_Q * rise)
                aligned = interpolate(raw, np.r_[front_time, raw[-1, 0]])
                dynamic_ref = np.column_stack((aligned[:, :2], chemistry(aligned[:, 2], aligned[:, 3:], names)))
                clocks = [('M0', old.clock(parameters), None), ('M1_fixed_M0', m1.clock(parameters), m1)]
                for key, clock, rev in clocks:
                    def physical(times):
                        return dynamic_values(old, clock, times, rev)
                    legacy_dynamics.append(dynamic_metrics(key, physical, dynamic_ref, old, clock, rev, t_marks,
                                                           milestones, meta))
                if i in control_ids:
                    front_start, front_end = front_time[0], front_time[-1]
                    time = np.unique(np.r_[np.geomspace(max(front_start * .25, 1e-12), raw[-1, 0], 500),
                                           np.linspace(front_start * .95, front_end * 1.05, 600)])
                    ref_curve = interpolate(raw, time)
                    dynamic_ref = np.column_stack((ref_curve[:, 1], chemistry(ref_curve[:, 2], ref_curve[:, 3:], names)))
                    examples[f'state_{i}'] = np.stack([target, phase['M0'], phase['M1'], phase['M2']])
                    examples[f'temperature_{i}'] = phase_t
                    examples[f'time_{i}'] = time
                    examples[f'dynamic_{i}'] = np.stack([dynamic_ref, *[dynamic_values(old, clock, time, rev)[0]
                                                                     for _, clock, rev in clocks]])
                    examples[f'front_times_{i}'] = np.array([front_start, front_end])
        print(f'Phase comparison completed for {len(cases)} {split} states', flush=True)

    # Verify the inert extension with a positive nitrogen inventory on an independent phase path.
    inert = M2Phase(m2_thermo, 1120., np.array([12., 6.5, .2, 0., 0., 0., 15.]))
    conservation.append(dict(split='synthetic_phase', cohort='inert_N2', experiment_id='synthetic_N2',
                             temperature_K=inert.t0, density_kg_m3=float(inert.c0 @ m2_thermo.masses),
                             equivalence_ratio=float(inert.c0[0] / (2 * inert.c0[1])), **inert.audit(PHASE_POINTS)))
    totals = {}
    for name in ('train', 'test', 'sobol', 'boundary'):
        chosen = [r for r in phase_out if r['model'] == 'M2' and r['quantity'] in MAJOR
                  and name in (r['split'], r['cohort'])]
        summaries = {field:float(np.median([r['nmae_pct'] for r in chosen if r['quantity'] == field])) for field in MAJOR}
        by_case = {}
        for row in chosen:
            by_case.setdefault(row['experiment_id'], []).append(row['nmae_pct'])
        summaries['mean_of_major_per_case_median_pct'] = float(np.median([np.mean(part) for part in by_case.values()]))
        totals[name] = summaries
    passed = all(totals[name][field] <= GATE_PCT for name in ('train', 'test') for field in MAJOR)
    atomic_json(OUTPUT / 'gate.json', dict(phase_gate_passed=passed, engineering_limit_pct=GATE_PCT,
                median_nmae_pct=totals, rule='each major species median on both train and test must meet threshold',
                M2_kinetic_status='enabled' if passed else 'skipped_by_phase_gate'))
    if not passed:
        for case in test_cases:
            i = case['experiment_id']
            legacy_dynamics.append(dict(split='test', cohort=case['cohort'], experiment_id=i, **case['parameters'], model='M2',
                                        thermo_or_phase_status='skipped_by_phase_gate'))
    for name, records in [('equilibrium', equilibrium_out), ('phase_errors', phase_out), ('conservation', conservation),
                          ('radical_peaks', peaks), ('phase_runtime', numeric_time), ('case_errors', legacy_dynamics)]:
        write_csv(OUTPUT / f'{name}.csv', records)
    np.savez_compressed(OUTPUT / 'control_curves.npz', **examples)
    hashes = {str(path):sha256(path) for path in (source_path, SOURCE / 'plan.json', species_path, old_path, PHASE_SOURCE,
              thermo_paths['solver'], Path(__file__), Path(__file__).with_name('chemar_m2.py'),
              Path(__file__).with_name('chemar_global_reaction.py'), Path(__file__).with_name('chemar_reversible_study.py'),
              Path(__file__).with_name('chemar_m2_report.py'))}
    raw_hashes = [sha256(SOURCE / 'reference_profiles' / f'{c["experiment_id"]:04}.npz') for c in test_cases]
    atomic_json(OUTPUT / 'protocol.json', dict(train_ids=TRAIN_IDS, holdout_ids=[r['experiment_id'] for r in test_cases],
                controls=controls, phases_points=PHASE_POINTS, limits=LIMITS,
                normalization_floor=dict(concentration_mol_m3=CONC_FLOOR, pressure_Pa=PRESSURE_FLOOR),
                source_sha256=hashes, reference_collection_sha256=hashlib.sha256(''.join(raw_hashes).encode()).hexdigest(),
                solver=plan['levels']['D4'], legacy_kept_parameters=fixed, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, reproduction=['python scripts/chemar_m2_study.py',
                'python scripts/chemar_m2_report.py']))
    print('Phase gate:', passed, totals, flush=True)


if __name__ == '__main__':
    main()
