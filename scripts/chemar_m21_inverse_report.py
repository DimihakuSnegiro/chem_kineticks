"""Summarize the frozen M2.1 clock experiment and generate its plots."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_m21_inverse import OUTPUT, PHASE_SOURCE, TRAIN_IDS, FIELDS, kin_parameters
from chemar_m21_kinetics import rate_features
from chemar_independent_evaluate import write_csv
from chemar_dataset.storage import atomic_json, read_json, sha256


PRIMARY = ('M0', 'M1_fixed_M0', 'M21_joint', 'M21_joint_surrogate')
NAMES = {'M0':'M0', 'M1_fixed_M0':'M1 с коэффициентами M0', 'M21_joint':'M2.1 по CHEMAR',
         'M21_joint_surrogate':'M2.1 по суррогату'}
COLORS = ('#283b48', '#a2513d', '#9e732d', '#237f86', '#68558a')
METRICS = ('front_T_K_mae', 't03_error_pct', 'ignition_error_pct', 'front_width_error_pct',
           'phase_shifted_T_mae_K', 'terminal_T_K_error', 'equilibrium_T_K_error')


def read(name, root=OUTPUT):
    with (root / f'{name}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fmt(value, digits=4):
    return '—' if value is None or value == '' else f'{float(value):.{digits}g}'.replace('.', ',')


def stats(values):
    values = np.asarray(values)
    if not len(values):
        return dict(n=0, median=None, mean=None, p95=None, max=None, bias=None)
    absolute = abs(values)
    return dict(n=len(values), median=float(np.median(absolute)), mean=float(absolute.mean()),
                p95=float(np.percentile(absolute, 95)), max=float(absolute.max()), bias=float(values.mean()))


def table(cases):
    fields = (*METRICS, *[f'front_{field}_mae' for field in FIELDS], *[f'front_{field}_nmae_pct' for field in FIELDS],
              *[f'terminal_{field}_error' for field in FIELDS], *[f'equilibrium_{field}_error' for field in FIELDS])
    out = []
    for group, groups in [('train', ['train']), ('sobol', ['sobol']), ('boundary', ['boundary']), ('holdout', ['sobol', 'boundary'])]:
        rows = [row for row in cases if row['cohort'] in groups]
        labels = sorted({r['model'] for r in rows})
        for field in fields:
            paired = None
            for name in PRIMARY if group != 'train' else ():
                available = {r['experiment_id'] for r in rows if r['model'] == name and r[field] != ''}
                paired = available if paired is None else paired & available
            for name in labels:
                block = [r for r in rows if r['model'] == name]
                for subset in ('all_available', 'common_four') if paired and name in PRIMARY else ('all_available',):
                    values = [float(r[field]) for r in block if r[field] != ''
                              and (subset == 'all_available' or r['experiment_id'] in paired)]
                    out.append(dict(cohort=group, model=name, metric=field, subset=subset,
                                    excluded=len(block) - len(values), **stats(values)))
    return out


def profile_figures(coeff, singular, profiles, diagnostic):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for key, color, label in [('joint', COLORS[3], 'Совместная CHEMAR'), ('joint_surrogate', COLORS[4], 'По суррогату'),
                              (f'individual_{TRAIN_IDS[0]}', COLORS[1], f'Опыт {TRAIN_IDS[0]}')]:
        data = sorted((r for r in profiles if r['fit'] == key), key=lambda r: float(r['Ea_J_mol']))
        loss = np.array([float(r['loss']) for r in data])
        axes[0].plot([float(r['Ea_J_mol']) / 1000 for r in data], loss / loss.min(), 'o-', ms=2.5, color=color, label=label)
        row = singular[key]
        axes[2].semilogy([1, 2, 3], [float(row[f'singular_{s}']) for s in ('max', 'mid', 'min')], 'o-', color=color, label=label)
    axes[0].axhline(1.01, color='.5', ls=':')
    axes[0].set(xlabel='$E_a$, кДж/моль', ylabel='МНК / минимум профиля', yscale='log')
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set(xlabel='Номер сингулярного числа', ylabel='Сингулярное число якобиана', xticks=[1, 2, 3])
    individual = [c for label, c in coeff.items() if label.startswith('individual_')]
    axes[1].scatter([r['Ea_J_mol'] / 1000 for r in individual], [r['n'] for r in individual], c=COLORS[1], label='12 отдельных подгонок')
    axes[1].scatter([coeff['joint']['Ea_J_mol'] / 1000], [coeff['joint']['n']], c=COLORS[3], marker='D', label='Совместная')
    axes[1].set(xlabel='$E_a$, кДж/моль', ylabel='$n$')
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.16)
    fig.savefig(OUTPUT / 'figures/identifiability.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained', sharey=True)
    for ax, identifier in zip(axes, (TRAIN_IDS[0], TRAIN_IDS[1], TRAIN_IDS[-1])):
        rows = [r for r in diagnostic if r['experiment_id'] == str(identifier)]
        measured = [r for r in rows if r['accepted'] == 'True']
        t = np.array([float(r['T_K']) for r in measured])
        ax.scatter(t, [float(r['ln_k_eff']) for r in measured], color=COLORS[0], s=9, alpha=.62, label='Из CHEMAR')
        ts = np.linspace(t.min(), t.max(), 150)
        x = rate_features(ts)
        for key, color, name in [(f'individual_{identifier}', COLORS[1], 'Индивидуальная'), ('joint', COLORS[3], 'Совместная')]:
            ax.plot(ts, x @ kin_parameters(coeff[key]), color=color, label=name)
        ax.set(xlabel='T, K', title=f'Опыт {identifier}')
        ax.grid(alpha=.16)
    axes[0].set_ylabel('ln k, k в м³/(моль·с)')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / 'figures/effective_rate.png', dpi=170)
    plt.close(fig)


def trajectory_figures(protocol, data):
    fig, axes = plt.subplots(1, len(protocol['controls']), figsize=(13, 4), layout='constrained')
    names = ['CHEMAR', 'M0', 'M1', 'M2.1 по CHEMAR', 'M2.1 по суррогату']
    for ax, case in zip(axes, protocol['controls']):
        time = 1e6 * data[f'time_{case}']
        for i, name in enumerate(names):
            ax.plot(time, data[f'values_{case}'][i, :, 0], color=COLORS[i], lw=1.25, label=name, ls='--' if i == 4 else '-')
        ax.axvspan(*(1e6 * data[f'front_{case}']), color='0.90', zorder=-1)
        ax.set(title=f'Опыт {case}', xlabel='Время, мкс', xscale='log')
        ax.grid(alpha=.16)
    axes[0].set_ylabel('T, K')
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(OUTPUT / 'figures/temperature_time.png', dpi=170)
    plt.close(fig)

    case = protocol['controls'][1]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
    for ax, field, label in zip(axes.flat, ('H2', 'O2', 'H2O', 'H', 'O', 'OH'), ('H₂', 'O₂', 'H₂O', 'H', 'O', 'OH')):
        for i, name in enumerate(names):
            ax.plot(1e6 * data[f'time_{case}'], data[f'values_{case}'][i, :, 1 + FIELDS.index(field)],
                    color=COLORS[i], lw=1.25, label=name, ls='--' if i == 4 else '-')
        ax.axvspan(*(1e6 * data[f'front_{case}']), color='0.90', zorder=-1)
        ax.set(title=label, ylabel='C, моль/м³', xlabel='Время, мкс', xscale='log')
        ax.grid(alpha=.16)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f'Контрольный опыт {case}')
    fig.savefig(OUTPUT / 'figures/concentrations_time.png', dpi=170)
    plt.close(fig)


def main():
    protocol = read_json(OUTPUT / 'protocol.json')
    phase_protocol = read_json(PHASE_SOURCE / 'protocol.json')
    phase_hash = sha256(PHASE_SOURCE / 'predictor.joblib')
    if phase_hash != protocol['phase_sha256']:
        raise ValueError('The predictor used in the kinetic experiment differs from the frozen M2.1 artifact')
    atomic_json(OUTPUT / 'frozen_phase.json', dict(q_nodes=[0., .46, 1.], predictor_sha256=phase_hash,
                predictor=str(PHASE_SOURCE / 'predictor.joblib'), phase_implementation_sha256=phase_protocol['source']['model'],
                phase_protocol_sha256=sha256(PHASE_SOURCE / 'protocol.json')))
    synth = read_json(OUTPUT / 'synthetic.json')
    coeff = read_json(OUTPUT / 'coefficients.json')
    cases, optimisation, profiles, diagnostic, diagnostic_fits, runtime, balances, grids = (
        read(name) for name in ('case_errors','multistart','energy_profiles','k_eff_points','k_eff_fits','timing','conservation','grid_check'))
    profiles += read('energy_profiles_refined')
    summary = table(cases)
    write_csv(OUTPUT / 'summary.csv', summary)
    ix = {(r['cohort'], r['model'], r['metric'], r['subset']):r for r in summary}
    selected = {}
    for label in dict.fromkeys(r['fit'] for r in optimisation):
        rows = [r for r in optimisation if r['fit'] == label]
        best = min(rows, key=lambda r:float(r['loss']))
        selected[label] = dict(**best, starts=len(rows), within_one_pct=sum(float(r['loss']) <= 1.01 * float(best['loss']) for r in rows),
                               starts_at_bound=sum(any(r[k] != '0' for k in ('active_log_k', 'active_n', 'active_Ea')) for r in rows))
    write_csv(OUTPUT / 'identifiability.csv', list(selected.values()))
    profile_figures(coeff, selected, profiles, diagnostic)
    with np.load(OUTPUT / 'control_curves.npz', allow_pickle=False) as data:
        trajectory_figures(protocol, data)

    main_metrics = [('front_T_K_mae', 'MAE T на фронте, K'), ('front_H2_mae', 'MAE H₂, моль/м³'),
                    ('front_O2_mae', 'MAE O₂, моль/м³'), ('front_H2O_mae', 'MAE H₂O, моль/м³'),
                    ('front_H_mae', 'MAE H, моль/м³'), ('front_O_mae', 'MAE O, моль/м³'), ('front_OH_mae', 'MAE OH, моль/м³'),
                    ('front_pressure_Pa_mae', 'MAE давления, Па'), ('t03_error_pct', 'Ошибка t₀.₀₃, %'),
                    ('ignition_error_pct', 'Ошибка воспламенения, %'), ('front_width_error_pct', 'Ошибка длительности фронта, %'),
                    ('terminal_T_K_error', 'Ошибка T при 1 мс, K'), ('terminal_H2O_error', 'Ошибка H₂O при 1 мс, моль/м³'),
                    ('equilibrium_T_K_error', 'Ошибка стационарной T, K')]
    comparison = []
    for group in ('sobol','boundary','holdout'):
        for field, label in main_metrics:
            for name in PRIMARY:
                comparison.append(dict(metric_label=label, **ix[group,name,field,'all_available']))
    write_csv(OUTPUT / 'model_comparison.csv', comparison)

    lines = ['# CHEMAR. Идентификация кинетики M2.1', '',
             '## Зафиксированная фазовая геометрия', '',
             'Узлы q равны 0, 0,46 и 1. Средний узел соответствует $T_0+0{,}46(T_{UV}-T_0)$. '
             'Между соседними узлами q линейно параметризует состав. Температуру определяет баланс внутренней энергии, '
             'поэтому между узлами q и нормированный подъём температуры различаются. '
             'Состав промежуточного узла рассчитывает сохранённый предиктор M2.1. '
             '[Замороженная фазовая модель](../dataset_chemar_m21_v1/REPORT.md) · [Контрольная сумма фазовой модели](frozen_phase.json) · [Протокол](protocol.json)', '',
             'Для $z=-\ln(1-q)$ множитель $(1-q)$ сокращается аналитически. Интегрируется '
             '$dt/dz=C_*/[k(T)C_{H_2}C_{O_2}]$ раздельно на двух отрезках, со стыковкой в узле $q=0{,}46$. '
             'До $z=28$ используется квадратура Симпсона, при потере монотонности квадратуры применяется метод трапеций. '
             'Обращение времени сохраняет порядок фазовых состояний. Хвост после $z=28$ представлен равновесным состоянием. '
             '[Определение модифицированного закона Аррениуса IUPAC](https://goldbook.iupac.org/terms/view/M03963)', '',
             '## Верификация', '',
             '| Параметр | Задано | Восстановлено |', '|---|---:|---:|']
    for field, name, scale in [('ln_A', 'ln A', 1.), ('n', 'n', 1.), ('Ea_J_mol', '$E_a$, кДж/моль', 1000.)]:
        lines.append(f"| {name} | {fmt(synth['expected'][field] / scale, 7)} | {fmt(synth['recovered'][field] / scale, 7)} |")
    check = synth['checks']
    energy = max(float(r['energy_rel']) for r in balances)
    converged = max(float(r['max_T_delta_K']) for r in grids)
    time_delta = max(float(r['max_timing_delta_ns']) for r in grids)
    lines += ['', f"В синтетическом опыте максимальная относительная ошибка k(T) составила {fmt(check['max_k_relative_error'])}, "
              f"максимальная ошибка T — {fmt(check['max_T_error_K'])} K, концентраций — {fmt(check['max_species_error_mol_m3'])} моль/м³. "
              f'На проверочных траекториях максимальная невязка внутренней энергии составила {fmt(energy)}. '
              f'Сгущение сетки на {len(grids)} заранее выбранных состояниях изменило T максимум на {fmt(converged)} K '
              f'и временные отметки максимум на {fmt(time_delta)} нс. [Синтетический опыт](synthetic.json) · '
              '[Балансы](conservation.csv) · [Сходимость](grid_check.csv)', '', '## Диагностика эффективной скорости', '']
    accepted, rejected = [sum(int(row[field]) for row in diagnostic_fits) for field in ('accepted', 'rejected')]
    diag_summary = [fmt(np.median([float(r[name]) for r in diagnostic_fits])) for name in ('rmse_log', 'inverse_individual_rmse_log', 'inverse_joint_rmse_log')]
    lines += [f'Из компактных обучающих траекторий через T(q) извлечено {accepted} точек скорости. Среди точек, на которых '
              f'сравнимы два центральных шаблона, отброшено {rejected}. Использовались первые возрастания T, внутри одного '
              'отрезка, при $0{,}025\le q\le0{,}94$, с положительным $dt/dq$ и согласованностью производной PCHIP и '
              'двух секущих в пределах 20%. Минимальный временной интервал 1 пс. Множитель '
              '$C_{H_2}C_{O_2}(1-q)$ должен быть не менее $10^{-4}$ от начального произведения концентраций. '
              f'Медианная RMSE ln k по опытам составила {diag_summary[0]} для прямой регрессии на $k_{{eff}}$, '
              f'{diag_summary[1]} для индивидуальных временных подгонок и {diag_summary[2]} для совместной. '
              '[Диагностические точки](k_eff_points.csv) · [Подгонки k](k_eff_fits.csv)', '',
              '![Эффективные константы скорости](figures/effective_rate.png)', '',
              '## Взвешенный МНК и идентифицируемость', '',
              'Использованы прежние 9 дофронтовых и 49 фронтовых моментов, нормировки и равные веса температуры, '
              'трёх основных концентраций, времени воспламенения и t₀.₀₃. Моменты определены первым достижением '
              'T₀+400 K и T₀+0,03(Tкон−T₀). Недостижимые проверочные отметки имеют пустое поле и счётчик. '
              'На обучении такой случай остановил бы подгонку. Оптимизация проводится в координатах '
              '$(\ln k_{1100},n/10,E_a/(10^4R))$ с прежними границами и мультистартом, дополненным дифференциальной '
              'эволюцией. В подгонке по суррогату используется сохранённая модель с плотными временными отметками.', '',
              '| Вариант | ln A | n | Eₐ, кДж/моль | МНК | Число обусловленности |', '|---|---:|---:|---:|---:|---:|']
    for label in ('joint', 'joint_surrogate', 'half_time_weight', 'double_time_weight', *[f'without_{i}' for i in TRAIN_IDS[:3]]):
        row = selected[label]
        values = [row['ln_A'], row['n'], float(row['Ea_J_mol']) / 1000, row['loss'], row['condition']]
        lines.append(f"| {label} | {' | '.join(fmt(v) for v in values)} |")
    local = [selected[f'individual_{i}'] for i in TRAIN_IDS]
    bounds = sum(any(r[k] != '0' for k in ('active_log_k', 'active_n', 'active_Ea')) for r in local)
    energy_by_case = np.array([float(r['Ea_J_mol']) / 1000 for r in local])
    lines += ['', f'В 12 отдельных подгонках $E_a$ варьируется от {fmt(energy_by_case.min())} до {fmt(energy_by_case.max())} кДж/моль. '
              f'Границы активны у {bounds} из 12 лучших решений. В таблице идентифицируемости приведены ранги, '
              'сингулярные числа и число близких решений при разных стартах.', '']
    for key in ('joint', 'joint_surrogate', f'individual_{TRAIN_IDS[0]}'):
        block = [row for row in profiles if row['fit'] == key]
        cutoff = 1.01 * min(float(r['loss']) for r in block)
        near = [float(r['Ea_J_mol']) / 1000 for r in block if float(r['loss']) <= cutoff]
        lines.append(f'- {key}. На проверенной сетке в предел 1% от минимальной потери вошли $E_a$ от {fmt(min(near))} до {fmt(max(near))} кДж/моль.')
    lines += ['', 'Интервал задаёт близость МНК на рассмотренной сетке. [Все коэффициенты](coefficients.json) · '
              '[Мультистарты](multistart.csv) · [SVD](identifiability.csv) · [Широкий профиль](energy_profiles.csv) · '
              '[Уточнение у нижней границы](energy_profiles_refined.csv)', '',
              '![Идентифицируемость параметров](figures/identifiability.png)', '', '## Независимые состояния CHEMAR', '',
              'Проверочные траектории не использовались для подгонки кинетики. Эти состояния участвовали в выборе '
              'фазовой структуры на предыдущем этапе. В таблице приведены медианы абсолютных ошибок. '
              'M1 использует коэффициенты прямой ветви из M0. Терминальные значения M0 за пределами термоданных оставлены пустыми.', '',
              '| Группа | Модель | MAE T на фронте, K | Ошибка t₀.₀₃, % | Ошибка воспламенения, % | Ошибка ширины, % | Ошибка T при 1 мс, K |',
              '|---|---|---:|---:|---:|---:|---:|']
    for group, title in [('sobol','Соболь'), ('boundary','Границы')]:
        for name in PRIMARY:
            values = [ix[group,name,field,'all_available']['median'] for field in
                      ('front_T_K_mae', 't03_error_pct', 'ignition_error_pct', 'front_width_error_pct', 'terminal_T_K_error')]
            lines.append(f"| {title} | {NAMES[name]} | {' | '.join(fmt(v) for v in values)} |")
    local_score = ix['train','individual_on_own_train','front_T_K_mae','all_available']['median']
    joint_score = ix['train','joint_on_train','front_T_K_mae','all_available']['median']
    holdout = ix['holdout','M21_joint','front_T_K_mae','all_available']['median']
    alignment = ix['holdout','M21_joint','phase_shifted_T_mae_K','all_available']['median']
    transfer = [ix['holdout', f'M21_individual_{i}', 'front_T_K_mae', 'all_available']['median'] for i in TRAIN_IDS]
    paired = [row for row in cases if row['model'] == 'M21_joint' and row['cohort'] in ('sobol', 'boundary')]
    width = ix['holdout','M21_joint','front_width_error_pct','all_available']['median']
    induction_ratio = [fmt(np.median([float(row[key]) for row in paired if row[key] != '']))
                       for key in ('reference_induction_to_front_ratio', 'model_induction_to_front_ratio')]
    previous_shape = read('summary', PHASE_SOURCE)
    shape = {r['quantity']:fmt(r['median']) for r in previous_shape if r['model'] == 'M2.1_prediction'
             and r['scope'] == 'test' and r['metric'] == 'nmae_pct'}
    unavailable = ix['holdout','M0','terminal_T_K_error','all_available']['excluded']
    missing = sum(int(r['unreachable_landmarks']) for r in cases if r['model'] == 'M21_joint' and r['cohort'] != 'train')
    lines += ['', f'На своих 12 траекториях медианная MAE температуры составила {fmt(local_score)} K у отдельных подгонок '
              f'и {fmt(joint_score)} K у совместной. На 118 проверочных состояниях после диагностического совмещения '
              f'по t₀.₀₃ медиана для совместной модели меняется с {fmt(holdout)} до {fmt(alignment)} K. '
              f'Выходов M0 за термоданные при 1 мс — {unavailable}. Недостижимых проверочных отметок M2.1 — {missing}. '
              'В сводке есть статистика на общем допустимом подмножестве, раздельные ошибки радикалов, '
              'конечного состава и равновесия. [Сводка](summary.csv) · [Сравнение моделей](model_comparison.csv) · '
              '[Ошибки по опытам](case_errors.csv)', '',
              '## Структура и динамика', '',
              f"При одинаковой T фазовые медианы NMAE для H₂, O₂ и H₂O равны {shape['H2']}%, {shape['O2']}% и "
              f"{shape['H2O']}% соответственно. При сравнении в физическом времени оценка учитывает скорость движения по этой кривой. "
              f'Перенос одного фиксированного набора из индивидуальной подгонки даёт медианные MAE T по 118 опытам '
              f'от {fmt(min(transfer))} до {fmt(max(transfer))} K. Длительность фронта 10–90% у совместной модели '
              f'имеет медианную абсолютную ошибку {fmt(width)}%. Медиана отношения t₀.₀₃ к длительности фронта '
              f'равна {induction_ratio[0]} у CHEMAR и {induction_ratio[1]} у M2.1. '
              '[Фазовая проверка](../dataset_chemar_m21_v1/summary.csv)', '',
              '## Научный вывод', '',
              'Проверенное замыкание воспроизводит равновесие, заданное геометрией M2.1, и даёт значительную ошибку '
              'временной динамики даже при малой ошибке состава на одинаковой температуре. Индивидуальные параметры '
              'существенно уменьшают ошибку температуры на своей траектории, но перенос фиксированного набора между '
              'состояниями остаётся слабым. Совместные решения по CHEMAR и по суррогату практически совпадают и '
              'достигают нижней границы Eₐ. Восстановление трёх чисел на синтетике демонстрирует работоспособность '
              'решателя, а разброс по CHEMAR и зависимость от весов указывают на слабую устойчивость эффективных параметров.', '',
              'Соотношение индукционного времени и длительности фронта указывает на необходимость раздельно '
              'описывать индукцию и тепловыделение. Диагностическое совмещение t₀.₀₃ не устраняет ошибку фронта. '
              'Простого сдвига часов мало. Данные пока не поддерживают переход к обучению отображения начальных '
              'условий в три коэффициента этого замыкания. Сначала нужно проверить закон скорости тепловыделения '
              'при отдельно заданной индукции.', '',
              '![Температурные траектории](figures/temperature_time.png)', '',
              '![Концентрации во времени](figures/concentrations_time.png)', '', '## Вычислительная стоимость', '',
              'Учитываются расчёт термодинамической и фазовой геометрии, часы и выборка 2049 временных точек, '
              'включая температуру, давление и концентрации. Замеры выполнены без выгрузки на диск. '
              '[Время по опытам](timing.csv)', '',
              '| Модель | Построение геометрии, мс | Часы и выборка, мс | Полное время, мс |', '|---|---:|---:|---:|']
    for name in PRIMARY[:3]:
        rows = [r for r in runtime if r['model'] == name]
        values = [fmt(1000 * np.median([float(row[k]) for row in rows])) for k in ('preparation_s','sampled_clock_s','total_s')]
        lines.append(f"| {NAMES[name]} | {' | '.join(values)} |")
    lines += ['', '## Воспроизведение', '', '```powershell', 'python scripts/chemar_m21_inverse.py',
              'python scripts/chemar_m21_inverse_report.py', '```', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
