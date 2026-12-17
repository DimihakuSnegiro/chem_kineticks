"""Separate clock displacement and phase-composition error in the worst blind boundary case."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd

from chemar_blind_audit import OUTPUT, paths, verify
from chemar_dataset.storage import read_json, sha256
from chemar_independent_evaluate import interpolate
from chemar_m21_inverse import FRONT_Q, SPECIES, first_passage, load_inputs
from chemar_research_data import DATABASE


def frame_on_chemar_order(state, names):
    """Put projected states on the native detailed mechanism's columns."""
    return np.column_stack((state[:, :2], *[state[:, 2 + SPECIES.index(name)] if name in SPECIES
                                           else np.zeros(len(state)) for name in names]))


def audit_worst():
    plan = verify()
    with closing(sqlite3.connect(DATABASE)) as conn:
        selected = conn.execute("""SELECT experiment_id, front_T_K_mae FROM blind_case_errors WHERE cohort='boundary'
                                  ORDER BY front_T_K_mae DESC, experiment_id ASC LIMIT 1""").fetchone()
    if selected is None:
        raise ValueError('Blind boundary scores are missing from the consolidated archive')
    identifier, frozen_score = selected
    case = next(case for case in plan['cases'] if case['experiment_id'] == identifier)
    prediction = paths()['forecasts']
    clock = dict(joblib.load(prediction))[identifier]
    reference = OUTPUT / 'reference_profiles' / f'{identifier:04}.npz'
    with np.load(reference, allow_pickle=False) as data:
        raw = data['trajectory']
    _, _, _, _, _, _, _, model, _, _ = load_inputs()
    names = tuple(model.thermo.names)
    fields = ('temperature_K', 'pressure_Pa', *names)
    first, rise = raw[0, 1], raw[-1, 1] - raw[0, 1]

    def target_time(fractions):
        temp = first + rise * np.asarray(fractions)
        truth = np.array([first_passage(raw[:, 0], raw[:, 1], t) for t in temp])
        estimated = np.array(clock.landmarks(temp), dtype=float)
        if not np.isfinite(estimated).all():
            raise ValueError('A heat-release temperature is unreachable with the frozen prediction')
        return temp, truth, estimated

    temperature, t_ref, t_ml = target_time(FRONT_Q)
    thresholds = np.array([.03, .05, .10, .25, .46, .50, .75, .90, .97])
    mark_T, mark_ref, mark_ml = target_time(thresholds)
    i03, i10, i90 = [int(np.flatnonzero(thresholds == fraction)[0]) for fraction in (.03, .10, .90)]
    delay03, delay10 = [(mark_ml - mark_ref)[i] for i in (i03, i10)]
    width_ref = mark_ref[i90] - mark_ref[i10]
    width_ml = mark_ml[i90] - mark_ml[i10]
    width_ratio = width_ml / width_ref

    truth = interpolate(raw, t_ref)[:, 1:]
    direct = frame_on_chemar_order(clock.profile(t_ref), names)
    shifted03 = frame_on_chemar_order(clock.profile(t_ref + delay03), names)
    scaled = frame_on_chemar_order(clock.profile(mark_ml[i03] + (t_ref - mark_ref[i03]) * width_ratio), names)
    shifted10 = frame_on_chemar_order(clock.profile(t_ref + delay10), names)
    p, c = clock.phase.at_temperature(temperature)
    same_temperature = frame_on_chemar_order(np.column_stack((temperature, p, c)), names)
    if abs(np.mean(abs(direct[:, 0] - truth[:, 0])) - frozen_score) > 1e-8:
        raise ValueError('The replay did not reproduce the preregistered front MAE')
    if not np.allclose(same_temperature[:, 0], truth[:, 0], rtol=0., atol=1e-8):
        raise ValueError('The structural comparison must use exactly the same absolute temperature')

    modes = {
        'as_scored':direct,
        'aligned_at_t03':shifted03,
        'aligned_at_t03_and_width':scaled,
        'aligned_at_t10':shifted10,
        'same_temperature':same_temperature,
    }
    selected_phase = FRONT_Q >= .10
    thermal = []
    for label, values in modes.items():
        for window, keep in [('front_03_97', np.ones(len(FRONT_Q), dtype=bool)),
                             ('front_10_97', selected_phase)]:
            err = (values[:, 0] - truth[:, 0])[keep]
            thermal.append(dict(mode=label, window=window, count=len(err), mean_signed_K=float(err.mean()),
                                mae_K=float(abs(err).mean()), max_ae_K=float(abs(err).max())))

    concentration = []
    for j, field in enumerate(fields[1:], start=1):
        total = direct[:, j] - truth[:, j]
        induction = direct[:, j] - shifted03[:, j]
        release = shifted03[:, j] - same_temperature[:, j]
        structural = same_temperature[:, j] - truth[:, j]
        if not np.allclose(total, induction + release + structural, rtol=1e-11, atol=1e-11):
            raise ValueError(f'The signed timing/structure decomposition does not close for {field}')
        peak = max(1. if j == 1 else 1e-8, float(raw[:, j+1].max()))
        concentration.append(dict(channel=field, abs_MAE=float(abs(total).mean()),
                                  MAE_after_t03=float(abs(shifted03[:, j] - truth[:, j]).mean()),
                                  MAE_at_same_T=float(abs(structural).mean()),
                                  nMAE_pct_at_same_T=float(100 * abs(structural).mean() / peak),
                                  MAE_component_induction=float(abs(induction).mean()),
                                  MAE_component_heat=float(abs(release).mean()),
                                  signed_geometry_bias=float(structural.mean()), normalization_peak=peak))

    plot_time = np.linspace(t_ref[0] - .025*(t_ref[-1]-t_ref[0]),
                            t_ref[-1] + .025*(t_ref[-1]-t_ref[0]), 501)
    curve_truth = interpolate(raw, plot_time)[:, 1]
    temperature_time = pd.DataFrame(dict(time_from_t03_ref_ns=(plot_time-t_ref[0])*1e9, CHEMAR_K=curve_truth,
        ML_K=clock.profile(plot_time)[:, 0], aligned_t03_K=clock.profile(plot_time + delay03)[:, 0],
        aligned_t10_K=clock.profile(plot_time + delay10)[:, 0]))
    front_trace = pd.DataFrame(dict(fraction=FRONT_Q, temperature_K=temperature, t_ref_ns=t_ref*1e9, t_ML_ns=t_ml*1e9,
        delay_ns=(t_ml-t_ref)*1e9, delay_after_t03_ns=(t_ml-t_ref-delay03)*1e9,
        raw_temperature_error_K=direct[:,0]-truth[:,0], t03_aligned_temperature_error_K=shifted03[:,0]-truth[:,0],
        t10_aligned_temperature_error_K=shifted10[:,0]-truth[:,0]))
    geometrical_curves = []
    for j, name in enumerate(fields[1:], start=1):
        for i, t in enumerate(temperature):
            geometrical_curves.append(dict(channel=name, fraction=FRONT_Q[i], temperature_K=t,
                CHEMAR=truth[i, j], M21=same_temperature[i,j], same_T_error=same_temperature[i,j]-truth[i,j]))
    mark_table = pd.DataFrame(dict(fraction=thresholds, temperature_K=mark_T, CHEMAR_ns=mark_ref*1e9, ML_ns=mark_ml*1e9,
                                   delay_ns=(mark_ml-mark_ref)*1e9, delay_after_t03_ns=(mark_ml-mark_ref-delay03)*1e9))
    worst_index = int(np.argmax(abs(direct[:, 0] - truth[:, 0])))
    reference_at_max = float(temperature[worst_index])
    local_crossings = [first_passage(raw[:, 0], raw[:, 1], reference_at_max + dT) for dT in (-10., 10.)]
    local_heating_rate = 20e-9 / (local_crossings[1] - local_crossings[0])
    meta = dict(experiment_id=identifier, kind=case['kind'], parameters=case['parameters'],
                selection='maximum registered MAE of temperature on the boundary; ties by increasing ID',
                original_MAE_K=frozen_score, max_point_error_K=float(direct[worst_index,0]-truth[worst_index,0]),
                max_point_fraction=float(FRONT_Q[worst_index]), max_point_ref_T_K=reference_at_max,
                reference_local_rate_K_ns=float(local_heating_rate),
                delay_t03_ns=float(delay03*1e9), delay_t10_ns=float(delay10*1e9),
                delay_growth_t03_t10_ns=float((delay10-delay03)*1e9), width_ref_ns=float(width_ref*1e9),
                width_ML_ns=float(width_ml*1e9), width_relative_pct=float(100*(width_ratio-1)),
                t03_relative_pct=float(100 * delay03 / t_ref[0]),
                ML_model_sha256=read_json(paths()['models'])['ml_model_sha256'],
                frozen_prediction_sha256=sha256(prediction), detailed_case_sha256=sha256(reference),
                analysis_sha256=sha256(Path(__file__)), fitted=False, solver_rerun=False)
    tables = dict(blind_worst_thermal=pd.DataFrame(thermal), blind_worst_components=pd.DataFrame(concentration),
                  blind_worst_phase_curves=pd.DataFrame(geometrical_curves), blind_worst_front=front_trace,
                  blind_worst_markers=mark_table, blind_worst_time=temperature_time)
    return tables, meta


def main():
    tables, meta = audit_worst()
    with NamedTemporaryFile(prefix='chemar-case-audit-', suffix='.sqlite', dir=DATABASE.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with closing(sqlite3.connect(DATABASE)) as current, closing(sqlite3.connect(stage)) as updated:
            current.backup(updated)
            for name, values in tables.items():
                values.to_sql(name, updated, index=False, if_exists='replace')
            updated.execute('INSERT OR REPLACE INTO documents VALUES (?,?)', ('blind_worst_boundary', json.dumps(meta)))
            updated.commit()
            if updated.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('The case audit SQLite archive failed its integrity check')
        stage.replace(DATABASE)
    finally:
        if stage.exists():
            stage.unlink()
    print(f"Frozen blind boundary case {meta['experiment_id']}: induction delay {meta['delay_t03_ns']:.3f} ns, "
          f"additional delay until 10% {meta['delay_growth_t03_t10_ns']:.3f} ns")
    print(tables['blind_worst_thermal'].to_string(index=False))


if __name__ == '__main__':
    main()
