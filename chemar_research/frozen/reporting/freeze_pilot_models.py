"""Freeze CHEMAR pilot models and common-holdout errors from completed artifacts."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median

import numpy as np


SOURCES = {
    'one': ('dataset_pilot_arrhenius_fit', 'fit.json', 'predictions.csv'),
    'two': ('dataset_pilot_two_stage_fit', 'comparison.json', 'predictions.csv'),
    'dissociation': ('dataset_pilot_dissociation_fit', 'comparison.json', 'test_predictions.csv'),
    'table': ('dataset_pilot_heat_release_fit', 'comparison.json', 'test_predictions.csv'),
    'edge': ('dataset_pilot_edge_correction', 'comparison.json', 'test_predictions.csv'),
}
VARIANTS = (
    ('one_stage_beta_fixed', 'one', 'beta fixed at zero'),
    ('one_stage_beta_fitted', 'one', 'beta fitted'),
    ('two_stage_beta_fixed', 'two', 'induction + heat release, beta fixed at zero'),
    ('two_stage_beta_fitted', 'two', 'induction + heat release, beta fitted'),
    ('dissociation_beta_fixed', 'dissociation', 'beta fixed at zero'),
    ('dissociation_beta_fitted', 'dissociation', 'beta fitted'),
    ('tabulated_heat_release', 'table', 'refined heat release'),
    ('local_clock_correction', 'edge', 'edge correction'),
)
MONOMIALS = ['1', 'a', 'b', 'c', 'a^2', 'b^2', 'c^2', 'ab', 'ac', 'bc',
             'a^3', 'b^3', 'c^3', 'a^2b', 'a^2c', 'ab^2', 'b^2c', 'ac^2', 'bc^2', 'abc']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_value(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def summarize(model_id, rows):
    return dict(model_id=model_id, test_cases=len(rows),
                ignition_median_abs_pct=100 * median(abs(float(r['ignition_rel_error'])) for r in rows),
                ignition_max_abs_pct=100 * max(abs(float(r['ignition_rel_error'])) for r in rows),
                front_T_mae_median_K=median(float(r['front_same_time_mae_K']) for r in rows),
                front_T_mae_max_K=max(float(r['front_same_time_mae_K']) for r in rows),
                front_H2_mae_median_pct_of_peak=100 * median(float(r['front_H2_mae_peak_scaled']) for r in rows),
                front_H2O_mae_median_pct_of_peak=100 * median(float(r['front_H2O_mae_peak_scaled']) for r in rows),
                front_H2O_mae_max_pct_of_peak=100 * max(float(r['front_H2O_mae_peak_scaled']) for r in rows),
                terminal_T_median_abs_K=median(abs(float(r['final_T_error_K'])) for r in rows),
                terminal_T_max_abs_K=max(abs(float(r['final_T_error_K'])) for r in rows))


def build_bundle(artifacts):
    pilot = artifacts / 'dataset_pilot_42'
    manifest_path = pilot / 'manifest.json'
    manifest_hash = digest(manifest_path)
    manifest = json_value(manifest_path)
    plan_path = pilot / 'plan.jsonl'
    if digest(plan_path) != manifest['plan_sha256']:
        raise ValueError('The pilot plan does not match its manifest')
    plan = [json.loads(line) for line in plan_path.read_text(encoding='utf-8').splitlines()]
    ids = {split: [e['experiment_id'] for e in plan if e['split'] == split]
           for split in ('train', 'validation', 'test', 'control')}

    files, source_hashes = {}, {}
    for name in ('initial.yaml', 'species.yaml', 'reactions.yaml'):
        path = pilot / 'snapshot' / name
        if digest(path) != manifest['snapshot_sha256'][name]:
            raise ValueError(f'Pilot input checksum mismatch for {name}')
        files[f'chemar/{name}'] = path.read_bytes()
    species_hash = manifest['snapshot_sha256']['species.yaml']
    reports, results = {}, {}
    for name, (folder, report, errors) in SOURCES.items():
        json_path, csv_path = artifacts / folder / report, artifacts / folder / errors
        value = json_value(json_path)
        source_manifest = next(value[key] for key in ('pilot_manifest_sha256', 'reference_manifest_sha256') if key in value)
        source_species = next(value[key] for key in ('pilot_species_sha256', 'species_sha256') if key in value)
        if (source_manifest, source_species) != (manifest_hash, species_hash):
            raise ValueError(f'{name} uses a different pilot or thermodynamic database')
        reports[name] = value
        with csv_path.open(encoding='utf-8', newline='') as stream:
            results[name] = [row for row in csv.DictReader(stream) if row['split'] == 'test']
        source_hashes[name] = {f'{folder}/{report}': digest(json_path), f'{folder}/{errors}': digest(csv_path)}

    table_path = artifacts / SOURCES['table'][0] / 'heat_release_model.npz'
    if digest(table_path) != reports['table']['model_sha256']:
        raise ValueError('The tabulated heat-release coefficients have changed')
    files['heat_release_coefficients.npz'] = table_path.read_bytes()
    with np.load(table_path) as arrays:
        array_shapes = {name: list(arrays[name].shape) for name in arrays.files}
        if any(not np.all(np.isfinite(array)) for array in arrays.values()):
            raise ValueError('Nonfinite tabulated coefficient')

    models, summary, per_case, reference = {}, [], [], {}
    for model_id, source, label in VARIANTS:
        rows = [row.copy() for row in results[source] if row['model'] == label]
        if sorted(int(row['experiment_id']) for row in rows) != sorted(ids['test']):
            raise ValueError(f'{model_id} has a different or incomplete holdout')
        for row in rows:
            eid = row['experiment_id']
            initial_and_ref = tuple(float(row[key]) for key in ('temperature_K', 'density_kg_m3', 'equivalence_ratio', 'reference_ignition_s'))
            if reference.setdefault(eid, initial_and_ref) != initial_and_ref:
                raise ValueError(f'Inconsistent reference for experiment {eid}')
            row.pop('model')
            per_case.append(dict(model_id=model_id, **row))
        summary.append(summarize(model_id, rows))
        if source in ('one', 'two', 'dissociation'):
            params = reports[source]['models'][label]['parameters']
            if source == 'one':
                coefficients = {'heat_release': {key: params[key] for key in ('A', 'beta', 'Ea_kJ_mol', 'E_over_R_K', 'k_ref')}}
            else:
                coefficients = {key: params[key] for key in ('induction', 'heat_release')}
            models[model_id] = dict(family=source, coefficients=coefficients, active_bounds=params['active_bounds'])

    selection = reports['table']['selected']
    models['tabulated_heat_release'] = dict(
        family='table', induction_from='dissociation_beta_fitted', file='heat_release_coefficients.npz',
        sha256=reports['table']['model_sha256'], array_shapes=array_shapes,
        polynomial_feature_order=MONOMIALS, feature_scales=[1, .17, .2],
        clock_degree=selection['clock_degree'], composition_degree=selection['composition_degree'],
        clock_anchor=selection['anchor'], ridge_penalty=0.001, composition_prior_equilibrium_weight=0.001)
    edge = reports['edge']
    models['local_clock_correction'] = dict(
        family='edge', base_model='tabulated_heat_release', progress_anchor=.03,
        parameter_order=manifest['parameter_order'], calibration_bounds=edge['core_bounds'],
        support_bounds=edge['support_bounds'], interpolation=edge['selected']['method'],
        calibrated_quantity=edge['selected']['residual_scale'], normalized_axis_nodes=[0, .5, 1],
        coefficients=edge['selected']['values'])

    detailed = dict(reactions='chemar/reactions.yaml', species_thermodynamics='chemar/species.yaml',
                    effective_initial='chemar/initial.yaml',
                    solver_sha256=manifest['identity']['files']['solver_executable'],
                    copied_input_sha256={name: manifest['snapshot_sha256'][name] for name in ('initial.yaml', 'species.yaml', 'reactions.yaml')})
    registry = dict(schema_version=1, name='CHEMAR pilot v1', pilot_campaign_id=manifest['campaign_id'],
                    pilot_manifest_sha256=manifest_hash, plan_sha256=manifest['plan_sha256'], split_ids=ids,
                    constants=dict(R_J_mol_K=8.3144, standard_pressure_Pa=101325, reference_temperature_K=1100,
                                   reference_density_kg_m3=.18, reference_equivalence_ratio=1),
                    units=dict(induction_A_k_ref='s^-1', heat_k_ref='(m^3/mol)^0.5 s^-1',
                               heat_A='(m^3/mol)^0.5 s^-1 K^-beta', E_over_R_K='K', Ea_kJ_mol='kJ/mol'),
                    detailed_reference=detailed, models=models, artifact_sha256=source_hashes)
    files['coefficients.json'] = (json.dumps(registry, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    files['comparative_errors.csv'] = csv_bytes(summary)
    files['test_errors_by_experiment.csv'] = csv_bytes(per_case)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=Path('output'))
    parser.add_argument('--output', type=Path, default=Path('models/pilot_v1'))
    args = parser.parse_args()
    files = build_bundle(args.artifacts)
    for name, content in files.items():
        path = args.output / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'{path} is already frozen with different contents; use a new output version')
    for name, content in files.items():
        path = args.output / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print(f'Frozen {len(VARIANTS)} reduced variants and the detailed CHEMAR inputs in {args.output}')


if __name__ == '__main__':
    main()
