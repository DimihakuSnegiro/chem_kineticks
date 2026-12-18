"""Numerical and CLI validation. Run from any directory; production inputs stay intact.

Dependencies: numpy, scipy, PyYAML, matplotlib.
Build chemar and chemistry_checks first, then run:
    python tests/run_validation.py
Each case, log and CSV is kept under output/validation.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import yaml


ROOT = Path(__file__).resolve().parents[1]
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
R = 8.3144
P0 = 101325.0


class ReferenceModel:
    """Separate RHS, integrated together with the differential energy equation."""

    def __init__(self, species, reactions):
        self.species = species['species']
        self.reactions = reactions['reactions']
        self.names = [s['name'] for s in self.species]
        self.mass = np.array([s['molar_mass_kg_mol'] for s in self.species])
        self.atoms = np.array([[s['atoms'].get(a, 0) for s in self.species] for a in ('H', 'O', 'N')])
        self.left = np.array([[r['reactants'].get(n, 0) for n in self.names] for r in self.reactions])
        self.right = np.array([[r['products'].get(n, 0) for n in self.names] for r in self.reactions])
        self.nu = self.right - self.left
        self.dn = self.nu.sum(axis=1)
        self.reversible = np.array([r['reversible'] for r in self.reactions])
        self.parameters = np.array([[r['forward'][k] for k in ('A', 'n', 'activation_temperature_K')] for r in self.reactions])
        self.third = np.array(['third_body' in r for r in self.reactions])
        self.efficiencies = np.array([[r.get('third_body', {}).get('efficiencies', {}).get(n, r.get('third_body', {}).get('default_efficiency', 0)) for n in self.names] for r in self.reactions])

    def thermo(self, temperature):
        enthalpy, entropy, cp = [], [], []
        x = temperature / 10000
        for species in self.species:
            interval = next((p for p in species['thermo'] if temperature <= p['T_max']), species['thermo'][-1])
            b = interval['coefficients']
            enthalpy.append(b[2] - b[3] - 10000 * b[7] + 10000 * (b[5] * x - 2 * b[6] / x + b[8] * x**2 + 2 * b[9] * x**3 + 3 * b[10] * x**4))
            entropy.append(b[4] + b[5] + b[5] * math.log(x) - b[6] / x**2 + 2 * b[8] * x + 3 * b[9] * x**2 + 4 * b[10] * x**3)
            cp.append(b[5] + 2 * b[6] / x**2 + 2 * b[8] * x + 6 * b[9] * x**2 + 12 * b[10] * x**3)
        return np.array(enthalpy), np.array(entropy), np.array(cp)

    def reaction_rates(self, c, temperature):
        h, s, _ = self.thermo(temperature)
        a, n, ta = self.parameters.T
        t = max(temperature, 300)
        kf = a * t**n * np.exp(-ta / t) * temperature / t
        log_kc = -(self.nu @ (h - temperature * s)) / (R * temperature) + self.dn * math.log(P0 / (R * temperature))
        kr = np.where(self.reversible, kf * np.exp(-log_kc), 0)
        collider = np.where(self.third, self.efficiencies @ c, 1)
        forward = kf * np.prod(c**self.left, axis=1) * collider
        reverse = kr * np.prod(c**self.right, axis=1) * collider
        return forward, reverse

    def rhs(self, _, y):
        c, temperature = y[:-1], y[-1]
        forward, reverse = self.reaction_rates(c, temperature)
        source = self.nu.T @ (forward - reverse)
        h, _, cp = self.thermo(temperature)
        dt = -np.dot(h - R * temperature, source) / np.dot(c, cp - R)
        return np.r_[source, dt]


class Validation:
    def __init__(self, executable, checks, output):
        self.executable = executable.resolve()
        self.checks = checks.resolve()
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.documents = {n: yaml.safe_load((ROOT / 'data' / f'{n}.yaml').read_text(encoding='utf-8')) for n in ('species', 'reactions', 'initial')}
        self.model = ReferenceModel(self.documents['species'], self.documents['reactions'])
        self.records = []
        self.trajectories = {}
        self.settings = {}
        self.hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data').glob('*.yaml')}

    def check(self, name, function):
        start = time.perf_counter()
        try:
            details = function() or {}
            record = dict(name=name, status='PASS', details=details)
        except Exception as error:
            record = dict(name=name, status='FAIL', error=f'{type(error).__name__}: {error}')
        record['seconds'] = round(time.perf_counter() - start, 3)
        self.records.append(record)
        print(f"{record['status']} {name}: {record.get('error', record.get('details', {}))}", flush=True)
        self.save()

    def save(self):
        payload = dict(environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()), input_sha256=self.hashes, tests=self.records)
        (self.output / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    def command(self, name, args, timeout=90, environment=None):
        directory = self.output / name
        directory.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', MPLCONFIGDIR=str(self.output / 'matplotlib-cache'))
        if environment:
            env.update(environment)
        result = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace', timeout=timeout, env=env)
        (directory / 'stdout.txt').write_text(result.stdout, encoding='utf-8')
        (directory / 'stderr.txt').write_text(result.stderr, encoding='utf-8')
        return result

    def case(self, name, changes=None, expected=None, expected_text=None):
        documents = copy.deepcopy(self.documents)
        if changes:
            changes(documents)
        directory = self.output / name
        directory.mkdir(parents=True, exist_ok=True)
        # Dedicated output for every test, including invalid input cases.
        if documents['initial'].get('output', {}).get('csv') != '':
            documents['initial']['output']['csv'] = str(directory / 'trajectory.csv')
        for key, value in documents.items():
            (directory / f'{key}.yaml').write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding='utf-8')
        result = self.command(name, [self.executable, directory])
        if expected is not None:
            assert result.returncode == expected, f'exit={result.returncode}, stderr={result.stderr}'
            if expected_text:
                assert expected_text in result.stderr, f'expected {expected_text!r}; got {result.stderr!r}'
            return dict(exit=result.returncode, diagnostic=result.stderr.strip())
        assert result.returncode == 0, f'exit={result.returncode}, stderr={result.stderr}'
        self.settings[name] = documents['initial']
        return self.validate_csv(name, documents)

    def validate_csv(self, name, documents):
        path = self.output / name / 'trajectory.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            headers = next(reader)
            rows = list(reader)
        model = ReferenceModel(documents['species'], documents['reactions'])
        assert len(headers) == 8 + 3 * len(model.names) + 3 * len(model.reactions)
        assert len(headers) == len(set(headers))
        assert rows and all(len(row) == len(headers) for row in rows)
        values = np.array(rows, dtype=float)
        assert np.isfinite(values).all(), 'nonfinite CSV value'
        columns = {name: values[:, i] for i, name in enumerate(headers)}
        t = columns['time_s']
        assert t[0] == 0 and (np.diff(t) > 0).all(), 'timestamps not increasing'
        initial = documents['initial']
        assert t[-1] == initial['time_end_s'], 'did not reach end time'
        c = np.array([columns[f'c_{n}_mol_m3'] for n in model.names]).T
        temperature = columns['temperature_K']
        initial_fractions = np.array([initial['mole_fractions'].get(n, 0) for n in model.names])
        initial_concentrations = initial_fractions * initial['density_kg_m3'] / np.dot(initial_fractions, model.mass)
        assert np.max(abs(c[0] - initial_concentrations)) < 2e-13
        assert temperature[0] == initial['temperature_K']
        assert (c >= 0).all(), 'negative concentrations'
        assert (columns['density_kg_m3'] == initial['density_kg_m3']).all()
        rho = c @ model.mass
        mass_error = float(np.max(np.abs(rho / initial['density_kg_m3'] - 1)))
        atoms = c @ model.atoms.T
        atom_error = float(np.max(np.abs(atoms - atoms[0]) / np.maximum(1, np.abs(atoms[0]))))
        energy = columns['specific_internal_energy_J_kg'] * rho
        energy_error = float(np.max(np.abs(energy - energy[0])) / max(1, abs(energy[0])))
        assert mass_error < 1e-8 and atom_error < 1e-8 and energy_error < 1e-9, 'conservation violation'
        pressure = R * temperature * c.sum(axis=1)
        assert np.max(np.abs(pressure / columns['pressure_Pa'] - 1)) < 2e-14
        assert np.max(np.abs(columns['mean_molar_mass_kg_mol'] - rho / c.sum(axis=1))) < 2e-14
        for prefix, expected in [('mole_fraction_', c / c.sum(axis=1, keepdims=True)), ('mass_fraction_', c * model.mass / rho[:, None])]:
            fractions = np.array([columns[prefix + n] for n in model.names]).T
            assert np.max(np.abs(fractions - expected)) < 2e-14
            assert np.max(np.abs(fractions.sum(axis=1) - 1)) < 2e-14
        assert np.max(np.abs(columns['specific_enthalpy_J_kg'] - columns['specific_internal_energy_J_kg'] - columns['pressure_Pa'] / rho)) < 2e-8
        # Recompute exported thermodynamics and reaction rates independently at up to 30 times.
        rate_error = 0
        if initial['reverse_rates'] == 'thermodynamic':
            for i in np.unique(np.linspace(0, len(t) - 1, min(30, len(t)), dtype=int)):
                forward, reverse = model.reaction_rates(c[i], temperature[i])
                h, s, cp = model.thermo(temperature[i])
                expected_entropy = np.sum(c[i] * (s - R * np.log(np.maximum(c[i], 1e-300) * R * temperature[i] / P0))) / rho[i]
                assert abs(expected_entropy - columns['specific_entropy_J_kg_K'][i]) < 1e-8
                assert abs(np.dot(c[i], h) / rho[i] - columns['specific_enthalpy_J_kg'][i]) < 2e-8
                for j in range(len(model.reactions)):
                    for direction, expected in [('forward', forward[j]), ('reverse', reverse[j]), ('net', forward[j] - reverse[j])]:
                        actual = columns[f'reaction_{j+1}_{direction}_mol_m3_s'][i]
                        # Normalize net rates by gross turnover to avoid cancellation at equilibrium.
                        scale = max(1e-200, abs(forward[j]), abs(reverse[j]))
                        rate_error = max(rate_error, abs(actual - expected) / scale)
            assert rate_error < 1e-11, f'independent rate export error {rate_error}'
        self.trajectories[name] = dict(time=t, concentration=c, temperature=temperature, columns=columns)
        return dict(rows=len(t), columns=len(headers), final_temperature_K=float(temperature[-1]), final_pressure_Pa=float(pressure[-1]), max_mass_error=mass_error, max_energy_error=energy_error, max_atom_error=atom_error, rate_export_error=rate_error)

    def compare_reference(self):
        baseline = self.trajectories['baseline']
        y0 = np.r_[baseline['concentration'][0], baseline['temperature'][0]]
        end = baseline['time'][-1]
        solutions = []
        for method in ('Radau', 'BDF'):
            # Radicals start at zero: their absolute tolerance strongly affects ignition timing.
            solution = solve_ivp(self.model.rhs, (0, end), y0, method=method, rtol=2e-12, atol=np.r_[np.full(len(y0)-1, 1e-18), 1e-10], dense_output=True, max_step=1e-7)
            assert solution.success, solution.message
            solutions.append(solution)
        grid = np.linspace(0, end, 4001)
        reference_difference = float(np.max(np.abs(solutions[0].sol(grid)[-1] - solutions[1].sol(grid)[-1])))
        assert reference_difference < 0.002, f'Radau and BDF disagree by {reference_difference} K'
        reference = solutions[0]
        details = dict(reference_Radau_BDF_max_difference_K=reference_difference, Radau_rhs_evaluations=reference.nfev)
        ref_ignition = brentq(lambda t: reference.sol(t)[-1] - 2000, 0, end, xtol=1e-18)
        for name in ('baseline', 'refined', 'fine', 'large_initial_step', 'small_max_step', 'theta_half', 'theta_one'):
            if name not in self.trajectories:
                continue
            trajectory = self.trajectories[name]
            expected = reference.sol(trajectory['time'])
            temperature_error = float(np.max(np.abs(trajectory['temperature'] - expected[-1])))
            concentration_error = float(np.max(np.abs(trajectory['concentration'] - expected[:-1].T)))
            # Temperature crossing gives a useful timing error during ignition.
            ignition = float(np.interp(2000, trajectory['temperature'], trajectory['time']))
            details[name] = dict(max_temperature_error_K=temperature_error, max_concentration_error_mol_m3=concentration_error, final_temperature_error_K=float(abs(trajectory['temperature'][-1] - expected[-1, -1])), ignition_2000K_time_s=ignition, ignition_timing_difference_s=ignition-ref_ignition)
        self.reference = reference
        self.reference_comparison = details
        (self.output / 'reference_comparison.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
        assert details['fine']['max_temperature_error_K'] < details['refined']['max_temperature_error_K'] < details['baseline']['max_temperature_error_K'], 'refinement did not reduce trajectory error'
        assert details['fine']['max_temperature_error_K'] < 1, 'fine trajectory differs from independent reference by more than 1 K'
        return details

    def inert(self):
        trajectory = self.trajectories['pure_nitrogen']
        assert np.all(trajectory['concentration'] == trajectory['concentration'][0])
        assert np.max(abs(trajectory['temperature'] - trajectory['temperature'][0])) < 1e-9
        return dict(unchanged_composition=True, unchanged_temperature=True)

    def normalization(self):
        a = self.trajectories['baseline']
        b = self.trajectories['scaled_fractions']
        assert abs(a['temperature'][-1] - b['temperature'][-1]) < 1e-6
        assert np.max(abs(a['concentration'][-1] - b['concentration'][-1])) < 1e-8
        return dict(final_temperature_difference_K=float(abs(a['temperature'][-1] - b['temperature'][-1])))

    def analytic_integration(self, explicit):
        name = 'analytic_explicit_reverse' if explicit else 'analytic_irreversible'

        def changes(documents):
            coefficient = [0.] * 12
            coefficient[5] = 30.
            documents['species'] = dict(model='Glushko_Gurvich', species=[dict(name=n, molar_mass_kg_mol=0.002, atoms={'H': 2}, thermo=[dict(T_min=500., T_max=6000., coefficients=coefficient.copy())]) for n in ('A', 'B')])
            reaction = dict(reactants={'A': 1}, products={'B': 1}, reversible=explicit, forward=dict(A=12., n=0., activation_temperature_K=0.))
            if explicit:
                reaction['reverse'] = dict(A=3., n=0., activation_temperature_K=0.)
            documents['reactions'] = dict(units='SI_mol_m_s_K', reactions=[reaction])
            initial = documents['initial']
            initial.update(density_kg_m3=0.01, mole_fractions={'A': 0.8, 'B': 0.2}, time_end_s=0.5, reverse_rates='explicit' if explicit else 'thermodynamic')
            initial['solver'].update(initial_step_s=1e-4, max_step_s=0.01, relative_tolerance=1e-8, absolute_tolerance_mol_m3=1e-13)

        result = self.case(name, changes)
        trajectory = self.trajectories[name]
        t = trajectory['time']
        expected = 1 + 3 * np.exp(-15*t) if explicit else 4 * np.exp(-12*t)
        error = float(np.max(abs(trajectory['concentration'][:, 0] - expected)))
        assert error < 1e-4, f'error against exact exponential solution: {error}'
        assert np.max(abs(trajectory['temperature'] - 1100)) < 1e-8
        result['max_analytic_concentration_error_mol_m3'] = error
        return result

    def debug_validation(self):
        debug_executable = ROOT / 'build/chemar-debug' / f'chemar{EXE_SUFFIX}'
        assert debug_executable.is_file(), 'build Debug with _GLIBCXX_DEBUG and _GLIBCXX_ASSERTIONS first'
        original_executable = self.executable
        try:
            self.executable = debug_executable
            result = self.case('debug_baseline')
        finally:
            self.executable = original_executable
        a = self.trajectories['baseline']
        b = self.trajectories['debug_baseline']
        assert np.max(abs(a['concentration'][-1] - b['concentration'][-1])) < 1e-8
        assert abs(a['temperature'][-1] - b['temperature'][-1]) < 1e-6
        checks = self.command('debug_cpp_checks', [debug_executable.with_name(f'chemistry_checks{EXE_SUFFIX}'), ROOT / 'data'])
        # Both builds must reproduce exactly the same known interval-join defect.
        known = 'FAIL unique temperature inversion at thermodynamic interval joins:'
        failing_suites = [line for line in checks.stdout.splitlines() if line.startswith('FAIL ')]
        assert checks.returncode == 1 and len(failing_suites) == 1 and failing_suites[0].startswith(known), f'Unexpected debug failure: {checks.stdout}\n{checks.stderr}'
        assert not checks.stderr, checks.stderr
        result['bounds_checks'] = 'no additional failures; same known interval-join failure as Release'
        return result

    def plots(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import importlib.util
        spec = importlib.util.spec_from_file_location('chemar_plot_validation', ROOT / 'plot_results.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        old_args = sys.argv
        old_show = plt.show
        try:
            plt.show = lambda: None
            sys.argv = [str(ROOT / 'plot_results.py'), str(self.output / 'baseline' / 'trajectory.csv')]
            module.main()
            figures = [plt.figure(n) for n in plt.get_fignums()]
            assert len(figures) == 13, f'expected 13 figures, got {len(figures)}'
            for figure in figures:
                figure.canvas.draw()
            figures[0].savefig(self.output / 'temperature_plot_smoke.png', dpi=120)
            return dict(figures_rendered=len(figures), backend=matplotlib.get_backend())
        finally:
            sys.argv = old_args
            plt.show = old_show
            plt.close('all')

    def comparison_plot(self):
        import matplotlib.pyplot as plt
        reference = self.reference
        grid = np.linspace(0, self.trajectories['baseline']['time'][-1], 4001)
        figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(grid*1e6, reference.sol(grid)[-1], color='black', label='SciPy Radau reference')
        for name in ('baseline', 'refined', 'fine'):
            item = self.trajectories[name]
            axes[0].plot(item['time']*1e6, item['temperature'], label=name, alpha=.8)
            axes[1].plot(item['time']*1e6, item['temperature'] - reference.sol(item['time'])[-1], label=name)
        axes[0].set_ylabel('Temperature, K')
        axes[1].set_ylabel('Error against Radau, K')
        axes[1].set_xlabel('Time, microseconds')
        for axis in axes:
            axis.grid(alpha=.3)
            axis.legend()
        figure.tight_layout()
        figure.savefig(self.output / 'reference_comparison.png', dpi=150)
        plt.close(figure)
        return dict(path=str(self.output / 'reference_comparison.png'))


def set_initial(**values):
    def apply(documents):
        documents['initial'].update(values)
    return apply


def set_solver(**values):
    def apply(documents):
        documents['initial']['solver'].update(values)
    return apply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=ROOT / 'build/chemar' / f'chemar{EXE_SUFFIX}')
    parser.add_argument('--checks', type=Path, default=ROOT / 'build/chemar' / f'chemistry_checks{EXE_SUFFIX}')
    parser.add_argument('--output', type=Path, default=ROOT / 'output' / 'validation')
    args = parser.parse_args()
    validation = Validation(args.exe, args.checks, args.output)
    v = validation

    def cpp_checks():
        result = v.command('cpp_checks', [v.checks, ROOT / 'data'])
        assert result.returncode == 0, result.stdout
        return dict(summary=result.stdout.strip().splitlines()[-1])
    v.check('C++ numerical checks', cpp_checks)

    positive = [
        ('baseline', None),
        ('refined', set_solver(relative_tolerance=1e-7, absolute_tolerance_mol_m3=1e-12, max_step_s=2.5e-7)),
        ('fine', set_solver(relative_tolerance=1e-8, absolute_tolerance_mol_m3=1e-13, max_step_s=1e-7)),
        ('large_initial_step', set_solver(initial_step_s=1e-6)),
        ('small_max_step', set_solver(initial_step_s=1e-9, max_step_s=1e-8)),
        ('theta_half', set_solver(theta=0.5)),
        ('theta_one', set_solver(theta=1.0)),
        ('pure_nitrogen', set_initial(mole_fractions={'N2': 1})),
        ('pure_hydrogen', set_initial(mole_fractions={'H2': 1})),
        ('pure_oxygen', set_initial(mole_fractions={'O2': 1})),
        ('scaled_fractions', set_initial(mole_fractions={'H2': 6.667, 'O2': 3.333, 'N2': 5})),
        ('low_density', set_initial(density_kg_m3=0.001)),
        ('high_density', set_initial(density_kg_m3=1.8)),
        ('long_run', set_initial(time_end_s=0.001)),
        ('short_run', set_initial(time_end_s=1e-12)),
        ('endpoint_500K_inert', set_initial(temperature_K=500, mole_fractions={'N2': 1})),
        ('endpoint_6000K', set_initial(temperature_K=6000, time_end_s=1e-6)),
    ]
    positive.extend((f'temperature_{temperature}K', set_initial(temperature_K=temperature, time_end_s=1e-5)) for temperature in (600, 700, 800, 900, 1000, 1500, 2000, 3500, 5800))
    for name, changes in positive:
        v.check(name, lambda n=name, c=changes: v.case(n, c))
    v.check('inert gas remains unchanged', v.inert)
    v.check('mole fraction normalization invariance', v.normalization)
    v.check('independent Radau/BDF reference and tolerance convergence', v.compare_reference)
    v.check('full integration versus exact irreversible solution', lambda: v.analytic_integration(False))
    v.check('full integration versus exact explicit reverse solution', lambda: v.analytic_integration(True))
    v.check('Debug container bounds checks and Release agreement', v.debug_validation)

    invalid = [
        ('negative_density', set_initial(density_kg_m3=-1), 'Некорректное начальное состояние'),
        ('zero_density', set_initial(density_kg_m3=0), 'Некорректное начальное состояние'),
        ('nan_density', set_initial(density_kg_m3=float('nan')), 'Число в YAML не является конечным'),
        ('infinite_temperature', set_initial(temperature_K=float('inf')), 'Число в YAML не является конечным'),
        ('temperature_below_domain', set_initial(temperature_K=499), 'Начальная температура вне'),
        ('temperature_above_domain', set_initial(temperature_K=6001), 'Начальная температура вне'),
        ('negative_fraction', set_initial(mole_fractions={'H2': -1, 'O2': 2}), 'Некорректный состав смеси'),
        ('empty_composition', set_initial(mole_fractions={}), 'Некорректное начальное состояние'),
        ('unknown_species', set_initial(mole_fractions={'argon': 1}), 'Неизвестное вещество'),
        ('unsupported_mode', set_initial(mode='isothermal'), 'Реализован только режим IPR=3'),
        ('unknown_reverse_mode', set_initial(reverse_rates='unknown'), 'Некорректное значение reverse_rates'),
        ('missing_explicit_reverse', set_initial(reverse_rates='explicit'), 'Не заданы параметры Аррениуса'),
        ('zero_end_time', set_initial(time_end_s=0), 'Некорректные параметры интегрирования'),
        ('negative_end_time', set_initial(time_end_s=-1), 'Некорректные параметры интегрирования'),
        ('theta_too_low', set_solver(theta=0.49), 'Некорректные параметры интегрирования'),
        ('theta_too_high', set_solver(theta=1.01), 'Некорректные параметры интегрирования'),
        ('zero_rtol', set_solver(relative_tolerance=0), 'Некорректные параметры интегрирования'),
        ('zero_atol', set_solver(absolute_tolerance_mol_m3=0), 'Некорректные параметры интегрирования'),
        ('zero_min_step', set_solver(min_step_s=0), 'Некорректные параметры интегрирования'),
        ('initial_step_too_large', set_solver(initial_step_s=1e-5), 'Некорректные параметры интегрирования'),
        ('initial_step_too_small', set_solver(initial_step_s=1e-20), 'Некорректные параметры интегрирования'),
        ('zero_newton_iterations', set_solver(max_newton_iterations=0), 'Ожидалось положительное целое число'),
        ('too_many_newton_iterations', set_solver(max_newton_iterations=1001), 'Слишком большое число итераций'),
        ('zero_max_steps', set_solver(max_steps=0), 'Ожидалось положительное целое число'),
        ('loose_nonlinear_tolerance', set_solver(nonlinear_tolerance=0.01), 'Некорректные параметры интегрирования'),
        ('empty_csv_path', lambda d: d['initial']['output'].update(csv=''), 'Пустой путь к CSV'),
        ('zero_save_every', lambda d: d['initial']['output'].update(save_every=0), 'Ожидалось положительное целое число'),
        ('bad_thermo_model', lambda d: d['species'].update(model='NASA'), 'Неподдерживаемая термодинамическая модель'),
        ('bad_rate_units', lambda d: d['reactions'].update(units='CGS'), 'Ожидались единицы скорости реакции'),
        ('empty_reactions', lambda d: d['reactions'].update(reactions=[]), 'Пустой механизм реакций'),
        ('empty_species', lambda d: d['species'].update(species=[]), 'Неизвестное вещество'),
        ('negative_A', lambda d: d['reactions']['reactions'][0]['forward'].update(A=-1), 'Отрицательный предэкспоненциальный'),
        ('unbalanced_reaction', lambda d: d['reactions']['reactions'][0]['products'].update(OH=2), 'Реакция не сохраняет число атомов'),
        ('bad_mass', lambda d: d['species']['species'][0].update(molar_mass_kg_mol=-1), 'Некорректные данные вещества'),
        ('inconsistent_mass', lambda d: d['species']['species'][0].update(molar_mass_kg_mol=0.003), 'Реакция не сохраняет массу'),
        ('duplicate_species', lambda d: d['species']['species'].append(copy.deepcopy(d['species']['species'][0])), 'Некорректное или повторяющееся имя'),
        ('bad_csv_species_name', lambda d: d['species']['species'][0].update(name='H,2'), 'Некорректное или повторяющееся имя'),
        ('bad_coefficient_count', lambda d: d['species']['species'][0]['thermo'][0].update(coefficients=[1]), 'Ожидалось 12 коэффициентов'),
        ('interval_gap', lambda d: d['species']['species'][0]['thermo'][1].update(T_min=601), 'Некорректные термодинамические интервалы'),
        ('negative_third_body', lambda d: d['reactions']['reactions'][4]['third_body'].update(default_efficiency=-1), 'Отрицательная эффективность'),
        ('zero_stoichiometry', lambda d: d['reactions']['reactions'][0]['reactants'].update(H=0), 'Некорректный стехиометрический член'),
        ('step_limit', set_solver(max_steps=1), 'Достигнут предел числа попыток шага'),
        ('minimum_step_failure', set_solver(initial_step_s=1e-6, min_step_s=1e-6, max_step_s=1e-6, relative_tolerance=1e-12, absolute_tolerance_mol_m3=1e-17), 'Достигнут минимальный шаг'),
    ]
    for name, changes, text in invalid:
        v.check(f'reject {name}', lambda n=name, c=changes, t=text: v.case(n, c, expected=1, expected_text=t))

    def cli_error(name, args, code, text):
        result = v.command(name, args)
        assert result.returncode == code and text in result.stderr, f'exit={result.returncode}, stderr={result.stderr}'
        return dict(exit=result.returncode, diagnostic=result.stderr.strip())
    v.check('reject too many command line arguments', lambda: cli_error('bad_arguments', [v.executable, 'data', 'extra'], 2, 'Использование'))
    v.check('reject nonexistent data directory', lambda: cli_error('missing_data', [v.executable, v.output / 'does-not-exist'], 1, 'CHEMAR:'))

    def malformed_yaml(name, content, filename):
        directory = v.output / name
        directory.mkdir(parents=True, exist_ok=True)
        for key, value in v.documents.items():
            (directory / f'{key}.yaml').write_text(yaml.safe_dump(value, allow_unicode=True), encoding='utf-8')
        (directory / filename).write_text(content, encoding='utf-8')
        result = v.command(name, [v.executable, directory])
        assert result.returncode == 1 and 'CHEMAR:' in result.stderr, result.stderr
        return dict(exit=result.returncode, diagnostic=result.stderr.strip())

    v.check('reject broken YAML syntax', lambda: malformed_yaml('broken_yaml', 'species: [\n', 'species.yaml'))
    duplicate_composition = yaml.safe_dump(v.documents['initial'], allow_unicode=True).replace('  H2: 0.6667\n', '  H2: 0.6667\n  H2: 0.2\n')
    v.check('reject duplicate composition species', lambda: malformed_yaml('duplicate_composition', duplicate_composition, 'initial.yaml'))
    v.check('plot all exported quantities', v.plots)
    if hasattr(v, 'reference'):
        v.check('render reference comparison', v.comparison_plot)

    # Corrupted CSV inputs must yield a controlled argparse error, not a traceback.
    good = (v.output / 'baseline' / 'trajectory.csv').read_text(encoding='utf-8').splitlines()
    plot_bad = dict(empty='', header_only=good[0]+'\n', duplicate_header=good[0]+',time_s\n', missing_columns='time_s,temperature_K\n0,1100\n', nonfinite=good[0]+'\n'+good[1].replace(',1100,', ',nan,')+'\n', repeated_time='\n'.join([good[0], good[1], good[1]])+'\n', short_row=good[0]+'\n0,1100\n')
    for name, content in plot_bad.items():
        path = v.output / f'bad_plot_{name}.csv'
        path.write_text(content, encoding='utf-8')
        v.check(f'plot rejects {name}', lambda n=name, p=path: cli_error(f'plot_{n}', [sys.executable, ROOT / 'plot_results.py', p], 2, 'error:'))
    v.check('plot rejects unknown species', lambda: cli_error('plot_unknown_species', [sys.executable, ROOT / 'plot_results.py', v.output / 'baseline' / 'trajectory.csv', '--species', 'Ar'], 2, 'error:'))
    v.check('plot rejects missing CSV', lambda: cli_error('plot_missing_file', [sys.executable, ROOT / 'plot_results.py', v.output / 'absent.csv'], 2, 'error:'))

    def original_inputs_unchanged():
        current = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data').glob('*.yaml')}
        assert current == v.hashes
        return dict(unchanged=True)
    v.check('original YAML inputs unchanged', original_inputs_unchanged)
    passed = sum(record['status'] == 'PASS' for record in v.records)
    failed = len(v.records) - passed
    lines = [f'CHEMAR validation: {passed} passed, {failed} failed', f'Executable: {v.executable}', '']
    for record in v.records:
        lines.append(f"{record['status']}: {record['name']} ({record['seconds']} s)")
        lines.append(json.dumps(record.get('details', record.get('error')), ensure_ascii=False, indent=2))
    (v.output / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    print(lines[0], flush=True)
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
