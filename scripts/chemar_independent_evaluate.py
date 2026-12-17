"""Evaluate CHEMAR's frozen local-correction baseline on an independent holdout."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import platform
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from chemar_independent_reference import BASELINE_PATH, frozen_paths
from pilot_dissociation_fit import EquilibriumThermo
from pilot_edge_correction import correction, input_points, local_interpolator
from pilot_heat_release_fit import FrontStates, basis, first_passage, set_composition, timeline
from chemar_dataset.analysis import ignition_time, records, trajectory_path
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256


HORIZON = 1e-3
WHOLE_SAMPLES = 4097
FRONT_SAMPLES = 1025
BENCHMARK_SAMPLES = 2049
PHYSICAL_LIMITS = dict(mass_rel=1e-8, H_scaled=1e-8, O_scaled=1e-8, energy_scaled=1e-9,
                       eos_rtol=1e-12, eos_atol_Pa=1e-8)
R = 8.3144


class FrozenSurrogate:
    def __init__(self):
        pin, paths = frozen_paths()
        registry = read_json(paths['registry'])
        edge = registry['models'][pin['model_id']]
        self.table = registry['models'][edge['base_model']]
        with np.load(paths['coefficients']) as data:
            self.coefficients = {key: data[key] for key in data.files}
        self.interpolator = local_interpolator(np.array(edge['coefficients']), edge['interpolation'])
        self.core = np.array(edge['calibration_bounds'])
        self.support = np.array(edge['support_bounds'])
        self.scale = edge['calibrated_quantity']
        thermo = load_yaml(paths['species'])
        self.masses = np.array([s['molar_mass_kg_mol'] for s in thermo['species']])
        self.thermo = EquilibriumThermo(thermo)
        self.columns = ['time_s', 'temperature_K', 'pressure_Pa', *(f'c_{s}_mol_m3' for s in self.thermo.names)]

    def predict(self, experiment):
        """Evaluate the saved model using only the initial state of a single experiment."""
        p = experiment['parameters']
        x = np.array([experiment['mole_fractions'].get(s, 0.) for s in self.thermo.names])
        c0 = p['density_kg_m3'] * x / (x @ self.masses)
        t0 = p['temperature_K']
        initial = np.array([[0., t0, R * t0 * c0.sum(), *c0]])
        coef = self.coefficients
        batch = FrontStates([(experiment, initial)], self.thermo, coef['grid'])
        set_composition(batch, coef['composition'], self.table['composition_degree'])
        onset = np.exp(-coef['induction_log_rate'] - batch.inputs @ coef['induction_slopes'])
        clock_degree = self.table['clock_degree']
        first = np.exp((basis(batch.inputs, clock_degree) @ coef['clock'])[:, 0])
        shift = correction(input_points(batch.experiments), first, self.core, self.support,
                           self.interpolator, self.scale)
        time = timeline(batch, onset, coef['clock'], clock_degree, self.table['clock_anchor'], anchor_shift=shift)[0]
        values = np.column_stack((time, batch.temperature[0], batch.pressure[0], batch.full_concentrations[0]))
        endpoint = interpolate(values, np.array([HORIZON]))
        prediction = np.vstack((initial, values[(time > 0) & (time < HORIZON)], endpoint))
        if not np.isfinite(prediction).all() or not np.all(np.diff(prediction[:, 0]) > 0):
            raise ValueError('Frozen surrogate output is nonfinite or its time grid is not increasing')
        return prediction, float(shift[0])


def interpolate(curve, times):
    return np.column_stack((times, *(np.interp(times, curve[:, 0], y) for y in curve[:, 1:].T)))


def physical_errors(model, points, reference_initial):
    """CHEMAR threshold normalizations on the native, linearly interpolated surrogate states."""
    c0 = reference_initial[3:]
    c = points[:, 3:]
    t = points[:, 1]
    p = points[:, 2]
    rho0 = c0 @ model.masses
    atoms0 = c0 @ model.thermo.atoms
    u0, _ = model.thermo.energies(reference_initial[None, 1])
    energy0 = float(c0 @ u0[0])
    u, _ = model.thermo.energies(t)
    rho = c @ model.masses
    atoms = c @ model.thermo.atoms
    eos = R * t * c.sum(axis=1)
    return dict(mass_rel=float(np.max(abs(rho / rho0 - 1))),
                H_scaled=float(np.max(abs(atoms[:, 0] - atoms0[0])) / max(1, abs(atoms0[0]))),
                O_scaled=float(np.max(abs(atoms[:, 1] - atoms0[1])) / max(1, abs(atoms0[1]))),
                energy_scaled=float(np.max(abs(np.sum(c * u, axis=1) - energy0)) / max(1, abs(energy0))),
                eos_rel=float(np.max(abs(p / eos - 1))),
                eos_tolerance_utilization=float(np.max(abs(p - eos) /
                    (PHYSICAL_LIMITS['eos_atol_Pa'] + PHYSICAL_LIMITS['eos_rtol'] * abs(eos)))),
                minimum_concentration_mol_m3=float(c.min()), finite=bool(np.isfinite(points).all()))


def physical_audit(model, trajectory):
    native = physical_errors(model, trajectory, trajectory[0])
    # All intervals, including induction and the equilibrium hold, are sampled 31 times.
    fractions = np.arange(1, 32) / 32
    inner = trajectory[:-1, None, :] + np.diff(trajectory, axis=0)[:, None, :] * fractions[None, :, None]
    interior = physical_errors(model, inner.reshape(-1, trajectory.shape[1]), trajectory[0])
    flags = {name: interior[name] <= PHYSICAL_LIMITS[name] for name in ('mass_rel', 'H_scaled', 'O_scaled', 'energy_scaled')}
    flags.update(eos=interior['eos_tolerance_utilization'] <= 1,
                 nonnegative=interior['minimum_concentration_mol_m3'] >= 0, finite=interior['finite'])
    return dict(intervals=len(trajectory)-1, interior_points=inner.shape[0]*inner.shape[1],
                **{f'node_{key}': value for key, value in native.items()},
                **{f'between_{key}': value for key, value in interior.items()},
                **{f'between_{key}_passed': value for key, value in flags.items()})


def measures(errors, exact_max=None):
    absolute = np.abs(errors)
    return dict(samples=len(absolute), median_absolute=float(np.median(absolute)),
                rmse=float(np.sqrt(np.mean(errors**2))), mae=float(np.mean(absolute)),
                p95_absolute=float(np.quantile(absolute, .95)),
                max_absolute=float(np.max(absolute) if exact_max is None else exact_max))


def error_window(prediction, reference, start, end, count):
    sampled_time = np.linspace(start, end, count)
    error = interpolate(prediction, sampled_time)[:, 1:] - interpolate(reference, sampled_time)[:, 1:]
    # The exact absolute maximum of two piecewise-linear interpolants is at a union node.
    knots = np.union1d(prediction[:, 0], reference[:, 0])
    knots = np.r_[start, knots[(knots > start) & (knots < end)], end]
    exact_max = np.max(abs(interpolate(prediction, knots)[:, 1:] - interpolate(reference, knots)[:, 1:]), axis=0)
    return error, exact_max


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_parquet(path, columns):
    table = pq.read_table(path, columns=columns, use_threads=False)
    return np.column_stack([table[column].to_numpy() for column in columns])


def timings(root, model, selected):
    out = root / 'benchmark_trajectories'
    out.mkdir(exist_ok=True)
    grid = np.linspace(0, HORIZON, BENCHMARK_SAMPLES)

    def export(path, curve):
        np.savetxt(path, interpolate(curve, grid), fmt='%.16e', delimiter=',',
                   header=','.join(model.columns), comments='')

    rows = []
    for case, metadata in selected:
        id = case['experiment_id']
        raw = root / 'reference_serial' / metadata['csv']['path']
        start = perf_counter()
        table = arrow_csv.read_csv(raw, read_options=arrow_csv.ReadOptions(use_threads=False),
                                   convert_options=arrow_csv.ConvertOptions(include_columns=model.columns))
        reference = np.column_stack([table[key].to_numpy() for key in model.columns])
        export(out / f'{id:03}_chemar.csv', reference)
        reference_export = perf_counter() - start
        reference_solver = float(metadata['solver_seconds'])
        predictions, complete = [], []
        for _ in range(3):
            start = perf_counter()
            curve, _ = model.predict(case)
            predictions.append(perf_counter() - start)
            export(out / f'{id:03}_baseline.csv', curve)
            complete.append(perf_counter() - start)
        detailed = reference_solver + reference_export
        baseline_output = float(np.median(complete))
        rows.append(dict(experiment_id=id, chemar_native_solver_s=reference_solver,
                         chemar_common_output_stage_s=reference_export, chemar_total_s=detailed,
                         baseline_predict_median_s=float(np.median(predictions)), baseline_total_median_s=baseline_output,
                         common_output_rows=BENCHMARK_SAMPLES, speedup=detailed/baseline_output))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('output/dataset_chemar_independent_v1'))
    args = parser.parse_args()
    root = args.run
    design = read_json(root / 'independent_design.json')
    runs = read_json(root / 'reference_results.json')
    if design['baseline_manifest_sha256'] != sha256(BASELINE_PATH):
        raise ValueError('The baseline in this run is no longer the frozen model')
    model = FrozenSurrogate()
    paths = {}
    selected = []
    for campaign in ('reference_serial', 'reference_parallel'):
        directory = root / campaign
        for exp, metadata in records(directory):
            if metadata['status'] != 'success':
                raise ValueError(f"Missing C++ reference for experiment {exp['experiment_id']}")
            id = exp['experiment_id']
            if id in paths:
                raise ValueError(f'Duplicate C++ reference {id}')
            paths[id] = trajectory_path(directory, exp)
            if campaign == 'reference_serial':
                selected.append((exp, metadata))
    if sorted(paths) != sorted(case['experiment_id'] for case in design['cases']):
        raise ValueError('The reference set does not match the independent design')
    if sorted(e['experiment_id'] for e, _ in selected) != sorted(design['benchmark_ids']):
        raise ValueError('The serial benchmark set differs from its predeclared design')

    samples = defaultdict(list)
    extrema = defaultdict(list)
    per_case, invariants, states, pairs = [], [], [], []
    components = [('temperature', 'K'), ('pressure', 'Pa'), *((s, 'mol/m^3') for s in model.thermo.names)]
    for case in design['cases']:
        id, group = case['experiment_id'], case['group']
        # Freeze and evaluate the predictor from the design before opening the CHEMAR trajectory.
        prediction, shift = model.predict(case)
        states.append(prediction)
        reference = load_parquet(paths[id], model.columns)
        if reference[0, 0] != 0 or not np.isclose(reference[-1, 0], HORIZON, rtol=0, atol=1e-14):
            raise ValueError(f'Incomplete reference horizon for {id}')
        if not np.allclose(prediction[0, 1:], reference[0, 1:], rtol=1e-12, atol=1e-13):
            raise ValueError(f'Different initial states for baseline and CHEMAR in experiment {id}')
        delta_t = np.max(reference[:, 1]) - reference[0, 1]
        front = first_passage(reference, reference[0, 1] + np.array([.10, .25, .50, .75, .90])*delta_t)
        t_ref, t_model = ignition_time(reference[:, 0], reference[:, 1]), ignition_time(prediction[:, 0], prediction[:, 1])
        ign = np.array([t_model - t_ref]) if t_ref is not None and t_model is not None else np.array([])
        relative_ign = ign / t_ref * 100 if ign.size else ign
        species_peak = np.maximum(1e-8, reference[:, 3:].max(axis=0))
        info = dict(experiment_id=id, group=group, kind=case['kind'], **case['parameters'], shift_s=shift,
                    reference_ignition_s=t_ref, model_ignition_s=t_model, ignition_error_s=float(ign[0]) if ign.size else None,
                    ignition_error_percent=float(relative_ign[0]) if ign.size else None,
                    final_T_error_K=float(prediction[-1, 1] - reference[-1, 1]))
        five_errors = interpolate(prediction, front)[:, 1:] - interpolate(reference, front)[:, 1:]
        info['front_five_T_mae_K'] = float(np.mean(abs(five_errors[:, 0])))
        water_col = model.thermo.names.index('H2O')
        info['front_five_H2O_mae_pct_peak'] = float(100 * np.mean(abs(five_errors[:, water_col+2])) / species_peak[water_col])

        for name, start, stop, count in (('full', 0., HORIZON, WHOLE_SAMPLES), ('front_10_90', front[0], front[-1], FRONT_SAMPLES),
                                         ('terminal', HORIZON, HORIZON, 1)):
            error, max_error = error_window(prediction, reference, start, stop, count)
            for j, (quantity, unit) in enumerate(components):
                key = group, name, quantity, unit
                samples[key].append(error[:, j])
                extrema[key].append(max_error[j])
                if j >= 2:
                    key = group, name, quantity, '% reference peak'
                    samples[key].append(error[:, j] / species_peak[j-2] * 100)
                    extrema[key].append(max_error[j] / species_peak[j-2] * 100)
            if name == 'front_10_90':
                info.update(front_T_mae_K=float(np.mean(abs(error[:, 0]))), front_T_max_K=float(max_error[0]),
                            front_H2O_mae_pct_peak=float(np.mean(abs(error[:, water_col+2])) / species_peak[water_col] * 100))
        if ign.size:
            for values, unit in ((ign * 1e6, 'us'), (relative_ign, '% reference delay')):
                key = group, 'ignition_T0_plus_400', 'ignition_delay', unit
                samples[key].append(values)
                extrema[key].append(abs(values[0]))

        invariants.append(dict(experiment_id=id, group=group, **physical_audit(model, prediction)))
        per_case.append(info)
        # The plots need only a compact set of physical times around each reference front.
        plot_time = np.linspace(max(0, front[0] - 3e-6), min(HORIZON, front[-1] + 3e-6), 1201)
        pairs.append(np.column_stack((interpolate(reference, plot_time), interpolate(prediction, plot_time)[:, 1:])))
        if (id + 1) % 20 == 0 or id + 1 == len(design['cases']):
            print(f'Evaluated {id+1}/{len(design["cases"])}', flush=True)

    metrics = [dict(group=group, window=window, quantity=quantity, units=unit,
                    **measures(np.concatenate(errors), max(extrema[group, window, quantity, unit])))
               for (group, window, quantity, unit), errors in samples.items()]
    bench = timings(root, model, selected)
    for name, table in (('comparative_metrics.csv', metrics), ('per_experiment.csv', per_case),
                        ('physical_invariants.csv', invariants), ('timing.csv', bench)):
        write_csv(root / name, table)
    # Native arrays have the same number of knots for each case unless a model runs through the output horizon.
    offsets = np.r_[0, np.cumsum([len(state) for state in states])]
    np.savez_compressed(root / 'baseline_and_front_curves.npz', experiment_ids=np.array([r['experiment_id'] for r in per_case]),
                        columns=model.columns, native_offsets=offsets, baseline_native=np.concatenate(states), front_pairs=np.array(pairs))
    audit = {}
    flags = ('mass_rel', 'H_scaled', 'O_scaled', 'energy_scaled', 'eos', 'nonnegative', 'finite')
    for group in ('sobol', 'boundary'):
        group_rows = [row for row in invariants if row['group'] == group]
        audit[group] = dict(cases=len(group_rows), total_sampled_between_nodes=sum(row['interior_points'] for row in group_rows),
                            passed={flag: sum(row[f'between_{flag}_passed'] for row in group_rows) for flag in flags},
                            maxima={key: max(row[key] for row in group_rows) for key in group_rows[0]
                                    if key.startswith(('node_', 'between_')) and not key.endswith(('_passed', '_finite', '_mol_m3'))},
                            minimum_between_concentration=min(row['between_minimum_concentration_mol_m3'] for row in group_rows))
    atomic_json(root / 'evaluation.json', dict(baseline_sha256=sha256(BASELINE_PATH),
        design_sha256=sha256(root / 'independent_design.json'), reference_settings=runs['settings'],
        evaluation_grids=dict(full=WHOLE_SAMPLES, front_10_90=FRONT_SAMPLES, terminal=1),
        physical_limits=PHYSICAL_LIMITS, physical_audit=audit, benchmark=dict(
            machine=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
            detailed_total_median_s=float(np.median([r['chemar_total_s'] for r in bench])),
            detailed_native_median_s=float(np.median([r['chemar_native_solver_s'] for r in bench])),
            surrogate_total_median_s=float(np.median([r['baseline_total_median_s'] for r in bench])),
            surrogate_predict_median_s=float(np.median([r['baseline_predict_median_s'] for r in bench])),
            paired_speedup_median=float(np.median([r['speedup'] for r in bench]))),
        cohorts={group: dict(cases=sum(r['group'] == group for r in per_case),
                             with_ignition_pair=sum(r['group'] == group and r['ignition_error_s'] is not None for r in per_case))
                 for group in ('sobol', 'boundary')}))


if __name__ == '__main__':
    main()
