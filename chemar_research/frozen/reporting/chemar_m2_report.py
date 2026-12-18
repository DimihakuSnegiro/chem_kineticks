"""Build the comparative tables and figures for the M2 structural checkpoint."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_m2_study import (ARRHENIUS_SOURCE, FIELDS, MAJOR, OUTPUT, RADICALS, SPECIES, describe)
from chemar_dataset.storage import atomic_json, read_json
from chemar_independent_evaluate import write_csv


COLORS = {'CHEMAR':'#253948', 'M0':'#a44f38', 'M1':'#956d28', 'M2':'#227e84'}
NAMES = {'H2':'H₂', 'O2':'O₂', 'H2O':'H₂O', 'N2':'N₂', 'pressure_Pa':'Давление'}
MODELS = ('M0', 'M1_fixed_M0', 'M2')


def read(name, folder=OUTPUT):
    with (folder / f'{name}.csv').open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def fmt(n, digits=4):
    return '—' if n is None or n == '' else f'{float(n):.{digits}g}'.replace('.', ',')


def render_curves(protocol, geometry):
    controls = protocol['controls']
    fig, axes = plt.subplots(len(controls), len(SPECIES) - 1, figsize=(17, 8), layout='constrained')
    for i, case in enumerate(controls):
        t = geometry[f'temperature_{case}']
        values = geometry[f'state_{case}']
        for j, species in enumerate(SPECIES[:-1]):
            ax = axes[i, j]
            for index, model in enumerate(('CHEMAR', 'M0', 'M1', 'M2')):
                ax.plot(t, values[index, :, FIELDS.index(species)], color=COLORS[model], lw=1.2,
                        ls='--' if model == 'M1' else '-', label=model)
            ax.set_title(NAMES.get(species, species) if i == 0 else '')
            ax.grid(alpha=.16)
            if i == len(controls) - 1:
                ax.set_xlabel('T, K')
            if j == 0:
                ax.set_ylabel(f'Опыт {case}\nC, моль/м³')
    axes[0, 0].legend(loc='best', fontsize=7, frameon=False)
    fig.savefig(OUTPUT / 'figures/phase_concentrations.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(controls), figsize=(13, 3.7), layout='constrained')
    for case, ax in zip(controls, axes):
        time = geometry[f'time_{case}'] * 1e6
        values = geometry[f'dynamic_{case}']
        for j, model in enumerate(('CHEMAR', 'M0', 'M1')):
            ax.plot(time, values[j, :, 0], color=COLORS[model], label=model, lw=1.3)
        ax.axvspan(*(geometry[f'front_times_{case}'] * 1e6), color='0.85', zorder=-1)
        ax.set(xscale='log', xlabel='Время, мкс', title=f'Опыт {case}')
        ax.grid(alpha=.16)
    axes[0].set_ylabel('T, K')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / 'figures/legacy_temperature_time.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(len(controls), len(MAJOR), figsize=(10, 7), layout='constrained')
    for i, case in enumerate(controls):
        time = geometry[f'time_{case}'] * 1e6
        values = geometry[f'dynamic_{case}']
        for j, species in enumerate(MAJOR):
            ax = axes[i, j]
            for k, model in enumerate(('CHEMAR', 'M0', 'M1')):
                ax.plot(time, values[k, :, 1 + FIELDS.index(species)], color=COLORS[model], lw=1.3, label=model)
            ax.axvspan(*(geometry[f'front_times_{case}'] * 1e6), color='0.85', zorder=-1)
            ax.set(xscale='log', title=NAMES[species] if i == 0 else '')
            ax.grid(alpha=.16)
            if i == len(controls) - 1:
                ax.set_xlabel('Время, мкс')
            if j == 0:
                ax.set_ylabel(f'Опыт {case}\nC, моль/м³')
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.savefig(OUTPUT / 'figures/legacy_concentrations_time.png', dpi=165)
    plt.close(fig)


def render_distributions(eq, cases):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for ax, rows, column, title, labels in (
        (axes[0], eq, 'signed_error', 'Ошибка конечной T, K', ('M0', 'M1', 'M2')),
        (axes[1], cases, 'ignition_error_ns', 'Ошибка времени воспламенения, нс', ('M0', 'M1_fixed_M0')),
        (axes[2], cases, 'front_T_K_mae', 'MAE T на фронте, K', ('M0', 'M1_fixed_M0')),
    ):
        series = [[abs(float(r[column])) for r in rows if r['model'] == model and r[column] != ''] for model in labels]
        ax.boxplot(series)
        ax.set_xticks(np.arange(1, len(labels) + 1), [name.replace('_fixed_M0', '¹') for name in labels])
        ax.set_ylabel(title)
        ax.grid(axis='y', alpha=.18)
    axes[0].set_yscale('log')
    fig.savefig(OUTPUT / 'figures/temperature_and_ignition_errors.png', dpi=165)
    plt.close(fig)


def summary_table(phase, eq, dynamic):
    rows = []
    for scope in ('train', 'test', 'sobol', 'boundary'):
        eligible = [r for r in eq if scope in (r['split'], r['cohort'])]
        common_endpoint = {(r['experiment_id'], r['quantity']) for r in eligible if r['model'] == 'M0' and r['signed_error'] != ''}
        for other in ('M1', 'M2'):
            common_endpoint &= {(r['experiment_id'], r['quantity']) for r in eligible if r['model'] == other and r['signed_error'] != ''}
        for name in ('M0', 'M1', 'M2'):
            for field in FIELDS:
                block = [r for r in phase if r['model'] == name and r['quantity'] == field and scope in (r['split'], r['cohort'])]
                for metric in ('mae', 'rmse', 'max_ae', 'nmae_pct', 'nrmse_pct', 'max_normalized_ae_pct'):
                    rows.append(dict(scope=scope, segment='phase', model=name, quantity=field, metric=metric,
                                     excluded=0, **describe([float(r[metric]) for r in block])))
            for field in ('T_K', *FIELDS):
                block = [r for r in eq if r['model'] == name and r['quantity'] == field and scope in (r['split'], r['cohort'])]
                values = [abs(float(r['signed_error'])) for r in block if r['signed_error'] != '']
                rows.append(dict(scope=scope, segment='endpoint', model=name, quantity=field, metric='absolute_error',
                                 excluded=len(block) - len(values), **describe(values)))
                same = [abs(float(r['signed_error'])) for r in block if (r['experiment_id'], field) in common_endpoint]
                rows.append(dict(scope=scope, segment='common_endpoint', model=name, quantity=field, metric='absolute_error',
                                 excluded=len(block) - len(same), **describe(same)))
    for scope in ('test', 'sobol', 'boundary'):
        pooled = [r for r in dynamic if scope in (r['split'], r['cohort'])]
        for field in ('front_T_K_mae', *[f'front_{field}_mae' for field in FIELDS],
                      't03_error_ns', 'ignition_error_ns', 'terminal_T_error_K', 'unreachable_thresholds', 'out_of_thermo_at_1ms'):
            common = {r['experiment_id'] for r in pooled if r['model'] == 'M0' and r[field] != ''}
            common &= {r['experiment_id'] for r in pooled if r['model'] == 'M1_fixed_M0' and r[field] != ''}
            for model in MODELS:
                block = [r for r in pooled if r['model'] == model]
                for subset in ('available', 'common_M0_M1'):
                    if subset == 'common_M0_M1' and model == 'M2':
                        continue
                    values = [float({'True':1, 'False':0}.get(r[field], r[field])) for r in block
                              if r[field] != '' and (subset == 'available' or r['experiment_id'] in common)]
                    rows.append(dict(scope=scope, segment=subset, model=model, quantity=field, metric='absolute_error',
                                     excluded=len(block) - len(values), **describe(values)))
    return rows


def main():
    protocol = read_json(OUTPUT / 'protocol.json')
    gate = read_json(OUTPUT / 'gate.json')
    phase, eq, cases, balances, peaks, timing = (read(name) for name in ('phase_errors', 'equilibrium', 'case_errors',
                                                                       'conservation', 'radical_peaks', 'phase_runtime'))
    summary = summary_table(phase, eq, cases)
    write_csv(OUTPUT / 'summary.csv', summary)
    ix = {(r['scope'], r['segment'], r['model'], r['quantity'], r['metric']):r for r in summary}

    def median(scope, segment, name, field, metric='absolute_error'):
        model = 'M1_fixed_M0' if name == 'M1' and segment in ('available', 'common_M0_M1') else name
        return ix[scope, segment, model, field, metric]['median']

    fits = [row for row in read('multistart', ARRHENIUS_SOURCE) if row['fit'] == 'joint_detailed']
    previous_fit = min(fits, key=lambda row:float(row['loss']))
    phase_time = {name:float(np.median([float(row['preparation_s']) + float(row['evaluation_s']) for row in timing
                                       if row['model'] == name and row['split'] == 'test'])) * 1000
                  for name in ('M0', 'M1', 'M2')}
    comparison = []
    for scope in ('test', 'sobol', 'boundary'):
        compare = [('Конечная температура по стационарному состоянию, K', 'endpoint', 'T_K', 'absolute_error'),
                   ('Конечная температура по стационарному состоянию на общем подмножестве, K',
                    'common_endpoint', 'T_K', 'absolute_error'),
                   ('Температура при 1 мс, K', 'available', 'terminal_T_error_K', 'absolute_error'),
                   ('Температура при 1 мс на общем подмножестве M0/M1, K', 'common_M0_M1', 'terminal_T_error_K', 'absolute_error'),
                   ('Температура на фронте, K', 'available', 'front_T_K_mae', 'absolute_error'),
                   ('Момент t₀.₀₃, нс', 'available', 't03_error_ns', 'absolute_error'),
                   ('Время воспламенения, нс', 'available', 'ignition_error_ns', 'absolute_error')]
        compare.extend((f'{NAMES.get(name, name)} при одинаковой T, %', 'phase', name, 'nmae_pct') for name in FIELDS)
        for name in FIELDS:
            unit = 'Па' if name == 'pressure_Pa' else 'моль/м³'
            compare.append((f'{NAMES.get(name, name)} на фронте в физическом времени, {unit}',
                            'available', f'front_{name}_mae', 'absolute_error'))
        for label, segment, field, metric in compare:
            row = dict(scope=scope, metric=label)
            for name in ('M0', 'M1', 'M2'):
                row[name] = None if name == 'M2' and segment == 'common_M0_M1' else median(scope, segment, name, field, metric)
            comparison.append(row)
    comparison += [dict(scope='test', metric='Число обусловленности совместной подгонки',
                        M0=float(previous_fit['condition']), M1=None, M2=None),
                   dict(scope='test', metric='Медиана времени построения и выборки фазового профиля, мс', **phase_time)]
    write_csv(OUTPUT / 'model_comparison.csv', comparison)
    atomic_json(OUTPUT / 'coefficients.json', dict(M0=protocol['legacy_kept_parameters'],
                M1=dict(status='uses_M0_coefficients', **protocol['legacy_kept_parameters']),
                M2=dict(status=gate['M2_kinetic_status'], parameters=None)))

    with np.load(OUTPUT / 'control_curves.npz', allow_pickle=False) as geometry:
        render_curves(protocol, geometry)
    phase_end = [r for r in eq if r['split'] == 'test' and r['quantity'] == 'T_K']
    render_distributions(phase_end, cases)
    lines = ['# CHEMAR. Структурная проверка одностадийной модели M2', '',
             '**Контрольная точка по фазе не пройдена.** Сохранённая реализация M2 описывает фазовую траекторию. '
             'Кинетическая подгонка по CHEMAR и суррогату, синтетическое восстановление параметров, '
             'профили потерь и анализ идентифицируемости M2 отложены по условию ТЗ.', '',
             '## Данные и метод', '',
             'Геометрия M2 задаётся C(q)=(1−q)C₀+qCeq для H₂, O₂, H₂O, H, O, OH и инертного N₂. '
             'Использованы 12 фиксированных траекторий D4 и прежние 118 подробных расчётов CHEMAR при rtol=10⁻⁹. '
             'Проверочная выборка уже участвовала в выборе структуры M2. '
             'Температура получается из сохранения объёмной внутренней энергии. Давление рассчитано по идеальному газу. '
             'Сравнение выполнено на 513 равномерных точках абсолютной температуры от T₀ до верхней границы, '
             'достижимой всеми моделями и CHEMAR в данном опыте. Состав CHEMAR берётся при первом достижении температуры. '
             'Нормировка концентраций использует максимум по всей эталонной траектории с нижним порогом 10⁻⁸ моль/м³, '
             'для давления используется максимум с нижним порогом 1 Па. '
             '[Смысл условия UV](https://www.cantera.org/3.1/userguide/python-tutorial.html) · [Протокол](protocol.json)', '',
             '## Контрольная точка', '',
             '| Группа | Медианная NMAE H₂, % | O₂, % | H₂O, % |', '|---|---:|---:|---:|']
    for name, label in [('train', 'Обучающие 12'), ('test', 'Проверочные 118'), ('sobol', 'Соболь'), ('boundary', 'Границы')]:
        row = gate['median_nmae_pct'][name]
        lines.append(f"| {label} | {' | '.join(fmt(row[s]) for s in MAJOR)} |")
    lines += ['', 'Инженерный ориентир составляет 5% для каждого основного компонента. '
              'Фиксированная стехиометрическая прямая не воспроизводит промежуточный состав. '
              'Изменение A, n или Eₐ перемещало бы модель по той же кривой C(T). '
              '[Фазовые ошибки](phase_errors.csv) · [Контрольное решение](gate.json)', '',
              '## Сравнение моделей', '',
              'M0 использует ранее найденные совместные коэффициенты. M1 использует те же коэффициенты прямой ветви. '
              'В строке стационарной температуры M0 использовано формальное полное превращение в области термоданных. '
              'M0 и M1 дают одинаковую C(T) на общем интервале, поскольку используют одну стехиометрическую прямую. '
              'Динамика M2 и её коэффициенты отсутствуют вследствие контрольной точки.', '',
              '| Медиана по проверочным опытам | M0 | M1 с коэффициентами M0 | M2 |', '|---|---:|---:|---:|']
    for r in comparison:
        if r['scope'] == 'test':
            lines.append(f"| {r['metric']} | {' | '.join(fmt(r[name]) for name in ('M0', 'M1', 'M2'))} |")
    for name in ('M0', 'M1', 'M2'):
        block = [r for r in phase_end if r['model'] == name and r['signed_error'] != '']
        stats = describe([abs(float(r['signed_error'])) for r in block])
        lines.append('')
        lines.append(f"{name}. Стационарная температура. Доступно {stats['n']} из 118, средняя абсолютная ошибка "
                     f"{fmt(stats['mean'])} K, P95 {fmt(stats['p95'])} K, максимум {fmt(stats['max'])} K.")
    lines += ['', '[Сравнение моделей](model_comparison.csv) · [Медианы, средние, P95, максимумы и пропуски](summary.csv) · '
              '[Равновесие](equilibrium.csv) · [Динамика M0 и M1 по опытам](case_errors.csv)', '',
              '![Фазовые зависимости](figures/phase_concentrations.png)', '',
              '## Пики радикалов и балансы', '',
              'У M2 концентрации радикалов от нулевого начального значения до равновесного растут монотонно. '
              'Такое замыкание исключает промежуточный максимум. Для эталона использованы нативные точки до первого '
              'достижения верхней границы фазового сравнения. [Пики](radical_peaks.csv)', '',
              '| Радикал | Внутренних пиков CHEMAR из 118 | Медиана пика CHEMAR, моль/м³ | Медиана максимума M2, моль/м³ |',
              '|---|---:|---:|---:|']
    for field in RADICALS:
        block = [r for r in peaks if r['split'] == 'test' and r['model'] == 'M2' and r['species'] == field]
        internal = sum(r['reference_peak_interior'] == 'True' for r in block)
        ref, pred = [np.median([float(r[key]) for r in block]) for key in ('reference_peak_C_mol_m3', 'model_peak_C_mol_m3')]
        lines.append(f'| {field} | {internal} | {fmt(ref)} | {fmt(pred)} |')
    limits = [fmt(max(float(r[name]) for r in balances)) for name in ('mass_rel', 'elements_rel', 'energy_rel')]
    grid = fmt(max(float(r['grid_midpoint_interpolation_T_delta_K']) for r in balances))
    lines += ['', f'Максимальные относительные невязки массы, элементов и энергии составили {limits[0]}, {limits[1]} и '
              f'{limits[2]}. Проверены узлы, середины интервалов и отдельное состояние с N₂. Температура росла монотонно, '
              'концентрации оставались неотрицательны. Расхождение при линейной интерполяции температуры грубой сетки '
              f'и прямом расчёте в её серединах составило максимум {grid} K. В анализе C(T) использовано '
              'алгебраическое обращение баланса энергии. [Аудит](conservation.csv)', '',
              '## Динамика ранее зафиксированных моделей', '',
              'Контрольные состояния выбраны по геометрии начальных условий. Использованы первая точка прежнего '
              'хронометража, ближайшая к центру точка Соболя и наиболее удалённая от центра граничная точка. '
              'На графиках динамики M1 использует коэффициенты M0. [Выбор состояний](protocol.json)', '',
              '![Температура во времени](figures/legacy_temperature_time.png)', '',
              '![Концентрации во времени](figures/legacy_concentrations_time.png)', '',
              '![Распределения ошибок](figures/temperature_and_ignition_errors.png)', '',
              '## Научный вывод', '',
              'Равновесные радикалы устраняют почти всю ошибку конечного состояния M1. При этом улучшение '
              'стационарного состояния не устраняет заметную ошибку состава при том же T. Один отрезок '
              'между начальным и равновесным составами недостаточен для динамики CHEMAR в исследуемой области. '
              'Эффективность модифицированного закона Аррениуса, устойчивость отдельных коэффициентов, '
              'перенос единого набора и преимущество индивидуальных подгонок остаются открытыми для другой фазовой геометрии. '
              'Подбор параметров как функций начального состояния оставил бы то же структурное ограничение M2.', '',
              '## Воспроизведение', '', '```powershell', 'python scripts/chemar_m2_study.py',
              'python scripts/chemar_m2_report.py', '```', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
