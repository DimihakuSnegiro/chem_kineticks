"""Calibrate the heat-release clock near the cold, dense, rich edge of the pilot."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from pilot_dissociation_fit import EquilibriumThermo
from pilot_edge_calibration import ANCHOR, anchors
from pilot_heat_release_fit import (FrontStates, add_integrated_errors, basis, first_passage, inputs,
                                    load_composition_cases, set_composition, timeline)
from pilot_arrhenius_fit import score_at_times
from chemar_dataset.config import PARAMETERS, load_yaml
from chemar_dataset.storage import atomic_json, read_json, sha256


def input_points(records):
    return np.array([[e['parameters'][name] for name in PARAMETERS] for e in records])


def anchor_predictions(records, degree, clock):
    return np.exp((basis(inputs(records), degree) @ clock)[:, 0])


def to_records(rows):
    return [dict(parameters={name: row[name] for name in PARAMETERS}) for row in rows]


def local_interpolator(values, method):
    if method == 'linear':
        return RegularGridInterpolator([np.array([0., .5, 1.])] * 3, values)

    def quadratic(points):
        x = (2 * points - 1).T
        weights = np.stack((x * (x - 1) / 2, 1 - x*x, x * (x + 1) / 2), axis=-1)
        return np.einsum('ni,nj,nk,ijk->n', *weights, values)

    return quadratic


def correction(points, baseline, core, support, interpolate, scale):
    low, high = core.T
    # The taper is one in the calibration box and goes to zero at the enclosing box faces.
    width_low = low - support[:, 0]
    width_high = support[:, 1] - high
    below = np.maximum(0, low - points) / np.where(width_low > 0, width_low, 1)
    above = np.maximum(0, points - high) / np.where(width_high > 0, width_high, 1)
    d = np.clip(below + above, 0, 1)
    weights = np.prod((1 - d)**2 * (1 + 2*d), axis=1)
    weights[np.any((points < support[:, 0]) | (points > support[:, 1]), axis=1)] = 0
    normalized = np.clip((points - low) / (high - low), 0, 1)
    residual = interpolate(normalized)
    if scale == 'log ratio':
        residual = baseline * np.expm1(residual)
    return weights * residual


def plot(output, test, i, before, after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ref = test.reference[i]
    start, end = (test.target_times[i, 1] - 1.7e-6) * 1e6, (test.target_times[i, -1] + .8e-6) * 1e6
    time = np.linspace(start, end, 1200)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout='constrained')
    for ax, ref_col, model, label in ((axes[0], 1, test.temperature[i], 'Температура, K'),
                                      (axes[1], 5, test.concentrations[i, :, 2], 'H₂O, моль/м³')):
        ax.plot(time, np.interp(time * 1e-6, ref[:, 0], ref[:, ref_col]), label='CHEMAR', color='#192330', lw=2)
        for grid, name, color, style in ((before[i], 'Прежняя модель', '#a54c35', '--'),
                                         (after[i], 'Локальная поправка', '#267094', '-')):
            ax.plot(time, np.interp(time * 1e-6, grid, model), label=name, color=color, ls=style, lw=1.7)
        ax.set(xlabel='Время, мкс', ylabel=label)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False, loc='best', fontsize=9)
    fig.suptitle('Опыт 51')
    fig.savefig(output / 'case51_front.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/dataset_pilot_42'))
    parser.add_argument('--baseline', type=Path, default=Path('output/dataset_pilot_heat_release_fit'))
    parser.add_argument('--calibration', type=Path, default=Path('output/dataset_pilot_edge_study'))
    parser.add_argument('--corners', type=Path, default=Path('output/dataset_pilot_boundary_convergence/rtol_1e-09'))
    parser.add_argument('--output', type=Path, default=Path('output/dataset_pilot_edge_correction'))
    args = parser.parse_args()
    thermo_path = args.source / 'snapshot/species.yaml'
    baseline_path = args.baseline / 'comparison.json'
    baseline = read_json(baseline_path)
    model_file = args.baseline / 'heat_release_model.npz'
    manifest_hash, thermo_hash = sha256(args.source / 'manifest.json'), sha256(thermo_path)
    if (baseline['pilot_manifest_sha256'], baseline['species_sha256'], baseline['model_sha256']) != (
            manifest_hash, thermo_hash, sha256(model_file)):
        raise ValueError('The original clocks and pilot inputs do not match')
    selection = baseline['selected']
    if selection['anchor'] != 'absolute time':
        raise ValueError('The edge correction requires an absolute first landmark')
    model = np.load(model_file)
    degree = selection['clock_degree']

    calibration_path = args.calibration / 'anchors.json'
    calibration = read_json(calibration_path)
    grid_rows = calibration['campaigns']['grid']['anchors']
    validation_rows = calibration['campaigns']['centers']['anchors']
    core = np.array(calibration['core_bounds'])
    support = np.array([[1000., 1050.], [.18, .21], [1.10, 1.20]])
    axis = (np.array([0., .5, 1.]),) * 3
    normalized_grid = (input_points(to_records(grid_rows)) - core[:, 0]) / np.diff(core, axis=1).ravel()
    if not np.allclose(normalized_grid, np.stack(np.meshgrid(*axis, indexing='ij'), axis=-1).reshape(-1, 3)):
        raise ValueError('Unexpected order or coordinates in the 27-point calibration grid')
    grid_before = anchor_predictions(to_records(grid_rows), degree, model['clock'])
    grid_reference = np.array([row['t_03_s'] for row in grid_rows])
    val_points = input_points(to_records(validation_rows))
    val_before = anchor_predictions(to_records(validation_rows), degree, model['clock'])
    val_ref = np.array([row['t_03_s'] for row in validation_rows])
    candidates = []
    for scale, residual in (('seconds', grid_reference - grid_before), ('log ratio', np.log(grid_reference / grid_before))):
        for method in ('linear', 'quadratic'):
            values = residual.reshape(3, 3, 3)
            corrected = val_before + correction(val_points, val_before, core, support, local_interpolator(values, method), scale)
            candidates.append(dict(method=method, residual_scale=scale, values=values.tolist(),
                                   validation_rmse_s=float(np.sqrt(np.mean((corrected - val_ref)**2))),
                                   validation_max_abs_s=float(np.max(abs(corrected - val_ref)))))
    selected = min(candidates, key=lambda candidate: candidate['validation_rmse_s'])
    interpolate = local_interpolator(np.array(selected['values']), selected['method'])
    val_after = val_before + correction(val_points, val_before, core, support, interpolate, selected['residual_scale'])

    thermo = EquilibriumThermo(load_yaml(thermo_path))
    test_cases = [case for case in load_composition_cases(args.source, thermo) if case[0]['split'] == 'test']
    if [exp['experiment_id'] for exp, _ in test_cases] != baseline['test_ids']:
        raise ValueError('The original ten test experiments are required')
    grid = model['grid']
    test = FrontStates(test_cases, thermo, grid)
    set_composition(test, model['composition'], selection['composition_degree'])
    test.prepare_targets()
    onset = np.exp(-model['induction_log_rate'] - test.inputs @ model['induction_slopes'])
    points = input_points(test.experiments)
    for rows in (grid_rows, validation_rows):
        if np.any(np.all(np.isclose(points[:, None, :], input_points(to_records(rows))[None, :, :],
                                    rtol=0, atol=1e-12), axis=2)):
            raise ValueError('An original test point appears in calibration or validation')
    original_anchor = anchor_predictions(test.experiments, degree, model['clock'])
    shifts = correction(points, original_anchor, core, support, interpolate, selected['residual_scale'])
    before = timeline(test, onset, model['clock'], degree, selection['anchor'])
    after = timeline(test, onset, model['clock'], degree, selection['anchor'], anchor_shift=shifts)
    if not np.all(np.diff(after, axis=1) > 0):
        raise ValueError('The corrected clock must be strictly increasing')
    if np.any((shifts != 0) & (original_anchor + shifts <= onset)):
        raise ValueError('A corrected first landmark precedes the end of induction')

    old_rows = list(score_at_times(test, before, 'previous'))
    new_rows = list(score_at_times(test, after, 'edge correction'))
    add_integrated_errors(old_rows, test, before)
    add_integrated_errors(new_rows, test, after)
    unchanged = [e['experiment_id'] for i, e in enumerate(test.experiments) if np.array_equal(before[i], after[i])]
    if any(old['final_T_error_K'] != new['final_T_error_K'] for old, new in zip(old_rows, new_rows)):
        raise ValueError('A phase correction changed a terminal temperature')

    i = baseline['test_ids'].index(51)
    origin = test.full_reference[i]
    end_t = test.temperature[i, -1]
    t03_temp = origin[0, 1] + ANCHOR * (end_t - origin[0, 1])
    nominal_anchor = float(first_passage(origin, np.array([t03_temp]))[0])
    strict = next(load_composition_cases(args.calibration / 'diagnostic_51', thermo))[1]
    strict_anchor = float(first_passage(strict, np.array([t03_temp]))[0])
    strict_ignition = float(first_passage(strict, np.array([origin[0, 1] + 400]))[0])
    corners = anchors(args.corners, thermo)
    corner_t03 = anchor_predictions(to_records(corners), degree, model['clock'])
    for row, estimate in zip(corners, corner_t03):
        row['original_prediction_s'] = float(estimate)
    prev_marks = test.landmarks(before)[i]
    new_marks = test.landmarks(after)[i]
    ref_marks = test.target_times[i]
    shift_to_midpoint = ref_marks[3] - prev_marks[3]
    water = np.interp(np.interp(test.target_times[i, 1:], test.reference[i][:, 0], test.reference[i][:, 1]),
                      test.temperature[i], test.concentrations[i, :, 2])
    water_shape = float(np.mean(abs(water - test.target_species[i, :, 1])) / test.species_scales[i, 0, 1])
    report = dict(
        pilot_manifest_sha256=manifest_hash, species_sha256=thermo_hash, baseline_sha256=sha256(baseline_path),
        calibration_sha256=sha256(calibration_path), correction='shift the first heat landmark and subsequent heat knots',
        core_bounds=core.tolist(), support_bounds=support.tolist(), selected=selected, candidates=candidates,
        validation=dict(baseline_rmse_s=float(np.sqrt(np.mean((val_before - val_ref)**2))),
                        corrected_rmse_s=float(np.sqrt(np.mean((val_after - val_ref)**2))),
                        cases_improved=int(np.sum(abs(val_after - val_ref) < abs(val_before - val_ref))),
                        points=val_points.tolist(), reference_s=val_ref.tolist(), before_s=val_before.tolist(), after_s=val_after.tolist()),
        test_ids=baseline['test_ids'], unchanged_test_ids=unchanged, terminal_temperatures_identical=True,
        max_final_absolute_error_K=max(abs(r['final_T_error_K']) for r in new_rows), archived_corners=corners,
        case_51=dict(initial=test.experiments[i]['parameters'], nominal_t03_s=nominal_anchor, strict_t03_s=strict_anchor,
                     original_t03_s=float(original_anchor[i]), corrected_t03_s=float(original_anchor[i]+shifts[i]),
                     correction_s=float(shifts[i]), strict_ignition_s=strict_ignition,
                     duration_front_reference_s=float(ref_marks[-1]-ref_marks[1]),
                     duration_front_original_s=float(prev_marks[-1]-prev_marks[1]),
                     temperature_markers=['T0+400 K', '10%', '25%', '50%', '75%', '90%'],
                     reference_markers_s=ref_marks.tolist(), original_markers_s=prev_marks.tolist(),
                     corrected_markers_s=new_marks.tolist(), shift_to_align_50_percent_s=float(shift_to_midpoint),
                     H2O_same_temperature_mae_peak_scaled=water_shape, previous=old_rows[i], corrected=new_rows[i]))
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'comparison.json', report)
    with (args.output / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(old_rows[0]))
        writer.writeheader()
        writer.writerows(old_rows + new_rows)
    plot(args.output, test, i, before, after)
    print('Selected interpolation:', selected['method'], selected['residual_scale'])
    print('Case 51 clock correction (us):', 1e6 * shifts[i])
    print('Other test cases exactly unchanged:', unchanged)


if __name__ == '__main__':
    main()
