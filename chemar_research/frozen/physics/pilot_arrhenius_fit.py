"""Fit a three-species, adiabatic one-step model to the existing CHEMAR pilot."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import differential_evolution, least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chemar_dataset.analysis import ignition_time, records, trajectory_path
from chemar_dataset.config import load_yaml
from chemar_dataset.storage import atomic_json, sha256


R = 8.3144  # J/(mol K), matching CHEMAR
STANDARD_PRESSURE = 101325.0  # Pa, matching CHEMAR
REFERENCE_TEMPERATURE = 1100.0
ENERGY_SCALE = 10000.0  # Scale E_a/R in kelvin for the optimizer.
SPECIES = ('H2', 'O2', 'H2O')
STOICHIOMETRY = np.array([-1.0, -0.5, 1.0])
LANDMARKS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
COLUMNS = ('time_s', 'temperature_K', 'pressure_Pa', *(f'c_{s}_mol_m3' for s in SPECIES))


def load_cases(root):
    for experiment, metadata in records(root):
        if metadata.get('status') != 'success':
            raise ValueError(f'Incomplete case {experiment["experiment_id"]} in {root}')
        table = pq.read_table(trajectory_path(root, experiment), columns=list(COLUMNS))
        yield experiment, np.column_stack([table[column].to_numpy() for column in COLUMNS])


def molar_thermo(temperature, coefficients):
    """Return Glushko-Gurvich molar internal energy and Gibbs energy."""
    b = coefficients.T
    x = temperature[..., None] * 1e-4
    h = (b[2] - b[3] - 1e4 * b[7] - 2e4 * b[6] / x
         + x * (1e4 * b[5] + x * (1e4 * b[8] + x * (2e4 * b[9] + x * 3e4 * b[10]))))
    entropy = (b[4] + b[5] + b[5] * np.log(x) - b[6] / x**2
               + x * (2 * b[8] + x * (3 * b[9] + x * 4 * b[10])))
    return h - R * temperature[..., None], h - temperature[..., None] * entropy


def log_equilibrium(temperature, gibbs):
    return (-(gibbs @ STOICHIOMETRY) / (R * temperature)
            + STOICHIOMETRY.sum() * np.log(STANDARD_PRESSURE / (R * temperature)))


def log_quotient(concentrations):
    # The initial product concentration is zero, so log(Q) is negative infinity there.
    with np.errstate(divide='ignore'):
        return np.log(concentrations[..., 2]) - np.log(concentrations[..., 0]) - .5 * np.log(concentrations[..., 1])


class Batch:
    def __init__(self, cases, thermo, grid_size):
        self.experiments, self.reference = zip(*cases)
        initial = np.array([ref[0, 3:] for ref in self.reference])
        t0 = np.array([ref[0, 1] for ref in self.reference])
        species = {sp['name']: sp for sp in thermo['species']}
        intervals = [species[name]['thermo'][-1] for name in SPECIES]
        if t0.min() < max(record['T_min'] for record in intervals):
            raise ValueError('This pilot fit requires the three high-temperature thermo segments')
        coefficients = np.array([record['coefficients'] for record in intervals])
        initial_u, _ = molar_thermo(t0, coefficients)
        u0 = np.sum(initial * initial_u, axis=1)
        limit = np.minimum(initial[:, 0], 2 * initial[:, 1])

        def equilibrium_residual(temperature):
            u, g = molar_thermo(temperature, coefficients)
            extent = np.sum(initial * (initial_u - u), axis=1) / (u @ STOICHIOMETRY)
            concentrations = initial + extent[:, None] * STOICHIOMETRY
            residual = log_quotient(np.maximum(concentrations, 1e-300)) - log_equilibrium(temperature, g)
            return np.where(extent >= limit, np.inf, residual), extent

        lo = t0.copy()
        hi = np.full(t0.shape, min(record['T_max'] for record in intervals))
        if np.any(equilibrium_residual(lo)[0] >= 0) or np.any(equilibrium_residual(hi)[0] <= 0):
            raise ValueError('The three-species equilibrium is outside the thermodynamic range')
        for _ in range(44):
            mid = (lo + hi) / 2
            excess = equilibrium_residual(mid)[0] > 0
            hi = np.where(excess, mid, hi)
            lo = np.where(excess, lo, mid)
        equilibrium_t = (lo + hi) / 2
        equilibrium_x = equilibrium_residual(equilibrium_t)[1]
        self.z = np.linspace(0, np.sqrt(18), grid_size)**2
        remaining = np.exp(-self.z)[None, :] * equilibrium_x[:, None]
        extent = -np.expm1(-self.z)[None, :] * equilibrium_x[:, None]
        concentrations = initial[:, None, :] + extent[:, :, None] * STOICHIOMETRY
        self.concentrations = concentrations

        lo = np.broadcast_to(t0[:, None], remaining.shape).copy()
        hi = np.broadcast_to(equilibrium_t[:, None], remaining.shape).copy()
        for _ in range(40):
            mid = (hi + lo) / 2
            internal_energy, _ = molar_thermo(mid, coefficients)
            excess = np.sum(concentrations * internal_energy, axis=2) > u0[:, None]
            hi = np.where(excess, mid, hi)
            lo = np.where(excess, lo, mid)
        self.temperature = (hi + lo) / 2
        self.temperature[:, 0] = t0
        if np.any(np.diff(self.temperature, axis=1) < 0):
            raise ValueError('The one-step temperature is not monotone in reaction extent')
        self.pressure = R * self.temperature * concentrations.sum(axis=2)
        self.log_t_ratio = np.log(self.temperature / REFERENCE_TEMPERATURE)
        self.inv_t_scaled = ENERGY_SCALE * (1 / self.temperature - 1 / REFERENCE_TEMPERATURE)
        internal_energy, gibbs = molar_thermo(self.temperature, coefficients)
        drift = np.sum(concentrations * internal_energy, axis=2) - u0[:, None]
        if np.any(np.abs(drift) > 1e-9 * np.maximum(abs(u0[:, None]), 1)):
            raise ValueError('The one-step adiabatic energy residual is too large')
        driving_force = -np.expm1(log_quotient(concentrations) - log_equilibrium(self.temperature, gibbs))
        if np.any(driving_force <= 0):
            raise ValueError('The integration grid must approach equilibrium from the reactant side')
        self.time_integrand = remaining / (concentrations[:, :, 0] * np.sqrt(concentrations[:, :, 1]) * driving_force)

        self.prepare_targets()

    def prepare_targets(self):
        time_targets, temp_positions, species_targets, species_scales = [], [], [], []
        for reference, temperatures in zip(self.reference, self.temperature):
            time, temp = reference[:, 0], reference[:, 1]
            targets = temp[0] + np.r_[400, LANDMARKS * (temp.max() - temp[0])]
            if targets.max() >= temperatures[-1]:
                raise ValueError('A detailed-model landmark exceeds the one-step temperature range')
            crossings = []
            for target in targets:
                i = int(np.flatnonzero(temp >= target)[0])
                crossings.append(np.interp(target, temp[i-1:i+1], time[i-1:i+1]))
            time_targets.append(crossings)
            temp_positions.append(np.interp(targets, temperatures, np.arange(len(temperatures))))
            species_targets.append(np.column_stack([np.interp(crossings[1:], time, reference[:, j]) for j in (3, 5)]))
            species_scales.append(reference[:, [3, 5]].max(axis=0))
        self.target_times = np.array(time_targets)
        self.target_duration = self.target_times[:, -1] - self.target_times[:, 1]
        self.target_species = np.array(species_targets)
        self.species_scales = np.array(species_scales)[:, None, :]
        positions = np.array(temp_positions)
        self.index = positions.astype(int)
        self.fraction = positions - self.index

    def predict(self, parameters):
        log_k_ref, beta, scaled_energy = parameters
        inv_rate = np.exp(-log_k_ref - beta * self.log_t_ratio + scaled_energy * self.inv_t_scaled)
        return cumulative_trapezoid(self.time_integrand * inv_rate, self.z, axis=1, initial=0)

    def landmarks(self, times):
        left = np.take_along_axis(times, self.index, axis=1)
        right = np.take_along_axis(times, self.index + 1, axis=1)
        return left + self.fraction * (right - left)

    def residuals(self, parameters):
        return self.residuals_at_times(self.predict(parameters))

    def timing_residuals_at_landmarks(self, landmarks):
        landmark_error = np.log(landmarks / self.target_times) / np.sqrt(landmarks.shape[1])
        duration_error = np.log((landmarks[:, -1] - landmarks[:, 1]) / self.target_duration)
        return np.concatenate((landmark_error.ravel(), duration_error))

    def residuals_at_times(self, times):
        timing_error = self.timing_residuals_at_landmarks(self.landmarks(times))
        species = np.array([[np.interp(target, timeline, c[:, j]) for j in (0, 2)]
                            for target, timeline, c in zip(self.target_times[:, 1:], times, self.concentrations)])
        species_error = (species.transpose(0, 2, 1) - self.target_species) / self.species_scales
        species_error /= np.sqrt(species_error.shape[1] * species_error.shape[2])
        return np.concatenate((timing_error, species_error.ravel()))


def optimize(batch, fit_beta):
    def expand(p):
        return p if fit_beta else [p[0], 0.0, p[1]]

    starts = [(0.7, 0), (1.8, 0), (3.2, 0), (4.5, 0)]
    if fit_beta:
        starts += [(1.8, -5), (1.8, 5), (3.2, -5), (3.2, 5)]
    bounds = ([-20, -10, 0], [25, 10, 5]) if fit_beta else ([-20, 0], [25, 5])
    solutions = []
    for energy, beta in starts:
        times = batch.landmarks(batch.predict([0, beta, energy]))
        log_k = float(np.clip(np.median(np.log(times[:, 0] / batch.target_times[:, 0])), -19, 24))
        start = [log_k, beta, energy] if fit_beta else [log_k, energy]
        solutions.append(least_squares(lambda p: batch.residuals(expand(p)), start, bounds=bounds,
                                       max_nfev=100, diff_step=1e-4, ftol=1e-9))
    converged = [solution for solution in solutions if solution.success]
    if not converged:
        raise RuntimeError('Every least-squares start failed')
    best = min(converged, key=lambda x: x.cost)

    def center(energy, beta):
        # Both log-time terms are quadratic in log(k_ref). Search around their optimum.
        landmarks = batch.landmarks(batch.predict([0, beta, energy]))
        duration = landmarks[:, -1] - landmarks[:, 1]
        return (np.mean(np.log(landmarks / batch.target_times))
                + np.mean(np.log(duration / batch.target_duration))) / 2

    def unpack(p):
        offset, energy = p[:2]
        beta = p[2] if fit_beta else 0.0
        return np.array([center(energy, beta) + offset, beta, energy])

    def cost(p):
        parameters = unpack(p)
        if not bounds[0][0] <= parameters[0] <= bounds[1][0]:
            return np.inf
        residuals = batch.residuals(parameters)
        return float(np.dot(residuals, residuals) / 2)

    # A bigger offset alone would exceed the current best total cost.
    radius = np.sqrt(best.cost / len(batch.experiments))
    rate, exponent, energy = expand(best.x)
    start = [rate - center(energy, exponent), energy]
    search_bounds = [(-radius, radius), (0, 5)]
    if fit_beta:
        start.append(exponent)
        search_bounds.append((-10, 10))
    search = differential_evolution(cost, search_bounds, x0=start, seed=42, popsize=10,
                                    maxiter=50, tol=2e-7, polish=False)
    candidate = unpack(search.x)
    refined = least_squares(lambda p: batch.residuals(expand(p)), candidate if fit_beta else candidate[[0, 2]],
                            bounds=bounds, max_nfev=150, diff_step=1e-6, ftol=1e-10)
    best = min(best, refined, key=lambda x: x.cost)
    parameters, best_cost = np.array(expand(best.x)), float(best.cost)
    if search.fun < best_cost:
        parameters, best_cost = candidate, float(search.fun)
    log_k, beta, energy = parameters
    activation_temperature = energy * ENERGY_SCALE
    log_a = log_k - beta * np.log(REFERENCE_TEMPERATURE) + activation_temperature / REFERENCE_TEMPERATURE
    result = dict(k_ref=float(np.exp(log_k)), beta=float(beta),
                  Ea_kJ_mol=float(R * activation_temperature * 1e-3),
                  E_over_R_K=float(activation_temperature), A=float(np.exp(log_a)),
                  cost=best_cost, search_evaluations=search.nfev,
                  active_bounds=[name for name, value, allowed in zip(
                      ('log_k_ref', 'beta', 'scaled_activation_energy'), parameters, [(-20, 25), (-10, 10), (0, 5)])
                      if min(abs(value - allowed[0]), abs(value - allowed[1])) < 1e-5],
                  starts=[dict(success=bool(s.success), evaluations=s.nfev, cost=float(s.cost),
                               parameters=np.asarray(expand(s.x)).tolist()) for s in solutions])
    return parameters, result


def score(batch, parameters, label):
    return score_at_times(batch, batch.predict(parameters), label)


def score_at_times(batch, time_model, label):
    t_cross = batch.landmarks(time_model)
    for i, experiment in enumerate(batch.experiments):
        ref = batch.reference[i]
        times = time_model[i]
        grid = np.union1d(ref[:, 0], times[times <= ref[-1, 0]])
        d_temp = np.interp(grid, times, batch.temperature[i]) - np.interp(grid, ref[:, 0], ref[:, 1])
        out = dict(model=label, experiment_id=experiment['experiment_id'], split=experiment['split'],
                   **experiment['parameters'], reference_ignition_s=ignition_time(ref[:, 0], ref[:, 1]),
                   model_ignition_s=float(t_cross[i, 0]),
                   ignition_rel_error=float(t_cross[i, 0] / batch.target_times[i, 0] - 1),
                   front_duration_ratio=float((t_cross[i, -1] - t_cross[i, 1]) / batch.target_duration[i]),
                   front_same_time_mae_K=float(np.mean(np.abs(np.interp(batch.target_times[i, 1:], times,
                                                                       batch.temperature[i]) - np.interp(
                        batch.target_times[i, 1:], ref[:, 0], ref[:, 1])))),
                   max_same_time_T_error_K=float(np.max(np.abs(d_temp))),
                   final_T_error_K=float(d_temp[-1]),
                   final_P_rel_error=float(np.interp(grid[-1], times, batch.pressure[i]) / ref[-1, 2] - 1))
        for name, j in (('H2', 0), ('H2O', 2)):
            prediction = np.interp(batch.target_times[i, 1:], times, batch.concentrations[i, :, j])
            target = np.interp(batch.target_times[i, 1:], ref[:, 0], ref[:, 3+j])
            out[f'front_{name}_mae_peak_scaled'] = float(np.mean(np.abs(prediction - target)) / ref[:, 3+j].max())
        yield out


def summarize(rows):
    errors = ['ignition_rel_error', 'front_same_time_mae_K', 'max_same_time_T_error_K',
              'final_T_error_K', 'final_P_rel_error', 'front_H2_mae_peak_scaled', 'front_H2O_mae_peak_scaled']
    return dict(cases=len(rows), metrics={key: dict(zip(('median_absolute', 'p90_absolute', 'max_absolute'),
                    np.quantile(np.abs([row[key] for row in rows]), [.5, .9, 1]).tolist())) for key in errors},
                front_duration_ratio_median=float(np.median([row['front_duration_ratio'] for row in rows])))


def plot(output, batch, models):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    indexes = [i for i, e in enumerate(batch.experiments) if e['split'] == 'test']
    indexes.sort(key=lambda i: batch.target_times[i, 0])
    indexes = [indexes[0], indexes[len(indexes) // 2], indexes[-1]]
    fig, panels = plt.subplots(2, 3, figsize=(12, 6.1), layout='constrained')
    timelines = {label: batch.predict(parameters) * 1e6 for label, parameters in models.items()}
    for i, (temperature, species) in zip(indexes, panels.T):
        ref = batch.reference[i]
        for ax, column in [(temperature, 1), (species, 5)]:
            ax.plot(ref[:, 0] * 1e6, ref[:, column], label='CHEMAR', color='#171d27', lw=2)
        right = 1.75 * batch.target_times[i, 0] * 1e6
        for label, times in timelines.items():
            t = times[i]
            display_time = np.r_[t[t < right], right]
            temperature.plot(display_time, np.interp(display_time, t, batch.temperature[i]), label=label)
            species.plot(display_time, np.interp(display_time, t, batch.concentrations[i, :, 2]), label=label)
        temperature.set_title(f'Test case {batch.experiments[i]["experiment_id"]}')
        for ax in (temperature, species):
            ax.set_xlim(0, right)
            ax.grid(alpha=.18)
        species.set_xlabel('Time (µs)')
    panels[0, 0].set_ylabel('Temperature (K)')
    panels[1, 0].set_ylabel('H₂O (mol/m³)')
    panels[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(output / 'held_out_profiles.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_arrhenius_fit'))
    parser.add_argument('--corners', type=Path, help='Optional completed strict corner campaign')
    args = parser.parse_args()
    cases = list(load_cases(args.source))
    thermo_path = args.source / 'snapshot/species.yaml'
    thermo = load_yaml(thermo_path)
    training = [case for case in cases if case[0]['split'] == 'train']
    calibration = Batch(training, thermo, 1401)
    pilot = Batch(cases, thermo, 1401)
    fine_grid = Batch(cases, thermo, 2801)
    corners = Batch(list(load_cases(args.corners)), thermo, 1401) if args.corners else None
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, models, fit_report = [], {}, {}
    for label, fit_beta in [('beta fixed at zero', False), ('beta fitted', True)]:
        parameters, result = optimize(calibration, fit_beta)
        models[label] = parameters
        pilot_rows = list(score(pilot, parameters, label))
        fit_report[label] = dict(parameters=result, split_metrics={split: summarize(
            [r for r in pilot_rows if r['split'] == split]) for split in ('train', 'validation', 'test', 'control')})
        all_rows.extend(pilot_rows)
        coarse = pilot.landmarks(pilot.predict(parameters))
        dense = fine_grid.landmarks(fine_grid.predict(parameters))
        fit_report[label]['max_quadrature_refinement_relative_change'] = float(np.max(np.abs(coarse / dense - 1)))
        if corners is not None:
            corner_rows = list(score(corners, parameters, label))
            for row in corner_rows:
                row['split'] = 'corners'
            all_rows.extend(corner_rows)
            fit_report[label]['split_metrics']['corners'] = summarize(corner_rows)
        print(label, {key: result[key] for key in ('A', 'beta', 'Ea_kJ_mol', 'active_bounds')}, flush=True)

    with (args.output / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    atomic_json(args.output / 'fit.json', dict(
        reference_temperature_K=REFERENCE_TEMPERATURE, reference_campaign=str(args.source),
        reference_manifest_sha256=sha256(args.source / 'manifest.json'), species_sha256=sha256(thermo_path),
        corner_manifest_sha256=sha256(args.corners / 'manifest.json') if args.corners else None,
        reaction='H2 + 0.5 O2 <-> H2O',
        rate='k_f(T)*(c_H2*sqrt(c_O2) - c_H2O/K_c(T)); k_f(T)=A*T^beta*exp(-Ea/(R*T))',
        k_ref_units='(m^3/mol)^0.5 s^-1',
        pre_exponential_units='(m^3/mol)^0.5 s^-1 K^-beta',
        fit_targets='Equal squared-error weights per experiment for three groups: log times at T0+400 K '
                    'and 10/25/50/75/90% of the detailed temperature rise, log duration from 10 to 90%, '
                    'and peak-normalized H2/H2O at the five detailed physical landmark times',
        parameter_bounds=dict(log_k_ref=[-20, 25], beta=[-10, 10], E_over_R_K=[0, 50000]),
        models=fit_report))
    plot(args.output, pilot, models)


if __name__ == '__main__':
    main()
