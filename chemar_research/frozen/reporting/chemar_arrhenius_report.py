"""Summarize the global reaction inverse study and draw the validation plots."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_arrhenius_study import OUTPUT
from chemar_dataset.storage import read_json
from chemar_independent_evaluate import write_csv


def rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def values(group, key):
    return np.array([float(row[key]) for row in group if row[key] != ''])


def quantiles(group, key):
    data = abs(values(group, key))
    if not data.size:
        return dict(median=None, p95=None, max=None)
    return dict(median=float(np.median(data)), p95=float(np.percentile(data, 95)), max=float(data.max()))


def fmt(number):
    return '—' if number is None else f'{float(number):.5g}'.replace('.', ',')


def cell(group, key):
    return ' / '.join(fmt(group[f'{key}_{stat}']) for stat in ('median', 'p95', 'max'))


def plot(root, profiles, cases, representative, individual):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for label, caption, color in ((representative, 'Одна траектория', '#277681'),
                                  ('joint_detailed', '12 траекторий', '#a44f38')):
        curve = [row for row in profiles if row['fit'] == label]
        energy, loss = values(curve, 'Ea_J_mol') / 1000, values(curve, 'loss')
        mask = energy <= 850
        axes[0].plot(energy[mask], loss[mask] / loss.min(), 'o-', label=caption, color=color, markersize=3)
    axes[0].axhline(1.01, color='0.45', ls=':')
    axes[0].set(xlabel='$E_a$, кДж/моль', ylabel='МНК относительно минимума профиля', yscale='log')
    axes[0].legend(frameon=False)
    energies = [float(data['Ea_J_mol']) / 1000 for data in individual.values()]
    orders = [float(data['n']) for data in individual.values()]
    axes[1].scatter(energies, orders, color='#277681', s=24)
    axes[1].set(xlabel='$E_a$, кДж/моль', ylabel='$n$ отдельных подгонок')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(root / 'identifiability.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout='constrained')
    for ax, field, unit in zip(axes, ('front_T_mae_K', 'phase_relative_pct', 'ignition_relative_pct'),
                               ('MAE T на фронте, K', '|Ошибка фазы|, %', '|Ошибка воспламенения|, %')):
        series = [abs(values([r for r in cases if r['source'] == method and r['cohort'] == cohort], field))
                  for method in ('joint_detailed', representative.replace('detailed_', 'transfer_'))
                  for cohort in ('sobol', 'boundary')]
        ax.boxplot(series)
        ax.set_xticks([1, 2, 3, 4], ['Совм.\nСоболь', 'Совм.\nГраницы', 'Один\nСоболь', 'Один\nГраницы'])
        ax.set_ylabel(unit)
        ax.grid(axis='y', alpha=.18)
    fig.savefig(root / 'validation.png', dpi=165)
    plt.close(fig)


def main(root=OUTPUT):
    data = read_json(root / 'coefficients.json')
    cases = rows(root / 'case_errors.csv')
    starts = rows(root / 'multistart.csv')
    profiles = rows(root / 'energy_profiles.csv')
    balances = rows(root / 'conservation.csv')
    timers = rows(root / 'surrogate_inputs.csv')
    keys = ('front_T_mae_K', 'front_T_rmse_K', 'front_H2_mae_mol_m3', 'front_O2_mae_mol_m3',
            'front_H2O_mae_mol_m3', 'same_T_H2O_mae_mol_m3', 'ignition_relative_pct', 'phase_relative_pct',
            'final_T_bias_K', 'complete_conversion_T_bias_lower_bound_K')
    summary = {}
    for name, cohort in sorted({(row['source'], row['cohort']) for row in cases}):
        selected = [row for row in cases if row['source'] == name and row['cohort'] == cohort]
        row = dict(model=name, cohort=cohort, cases=len(selected),
                   final_outside_thermo=sum(row['final_outside_thermo'] == 'True' for row in selected),
                   front_cutoff_cases=sum(int(row['front_points_outside_thermo']) > 0 for row in selected))
        for key in keys:
            row.update({f'{key}_{name}': value for name, value in quantiles(selected, key).items()})
        summary[name, cohort] = row
    write_csv(root / 'summary.csv', list(summary.values()))
    representative = f"detailed_{data['train_ids'][0]}"
    plot(root, profiles, cases, representative, data['individual'])

    lines = ['# CHEMAR. Одностадийная обратная задача Аррениуса', '',
             '[Математическая постановка и воспроизведение](../../docs/CHEMAR_GLOBAL_ARRHENIUS.md) · '
             '[Архив фазового суррогата](../chemar_phase_gp_d4_v1.zip)', '',
             'Использованы 12 компактных обучающих траекторий D4 и 118 независимых подробных траекторий CHEMAR '
             'при rtol=10⁻⁹. Порядки реакции α=β=1 фиксированы. Обучающие идентификаторы '
             + ', '.join(map(str, data['train_ids'])) + '.', '',
             '## Прямая модель и синтетическое восстановление', '',
             '| Синтетика | ln A | n | Eₐ, кДж/моль |', '|---|---:|---:|---:|']
    for name, label in [('expected', 'Задано'), ('recovered', 'Восстановлено')]:
        x = data['synthetic'][name]
        lines.append(f"| {label} | {fmt(x['ln_A'])} | {fmt(x['n'])} | {fmt(x['Ea_J_mol'] / 1000)} |")
    worst = [fmt(values(balances, key).max()) for key in ('mass_rel', 'atoms_rel', 'energy_rel')]
    lines += ['', f'Максимальные относительные невязки массы, атомов и энергии на сетке и между узлами составили '
              f'{worst[0]}, {worst[1]} и {worst[2]} соответственно. Синтетическая смесь содержала N₂. '
              '[Аудит балансов](conservation.csv)', '', '## Коэффициенты и устойчивость', '',
              '| Подгонка | ln A | n | Eₐ, кДж/моль | МНК | Число обусловленности |',
              '|---|---:|---:|---:|---:|---:|']
    named = [(representative, f"CHEMAR, опыт {data['train_ids'][0]}"), ('joint_detailed', 'CHEMAR, совместная'),
             ('joint_surrogate_diagnostic', 'По суррогатным траекториям')]
    named += [(key, f"Без опыта {key.split('_')[-1]}") for key in data['sensitivity'] if key.startswith('without_')]
    named += [('half_timing_weight', 'Половинный вес времён'), ('double_timing_weight', 'Двойной вес времён')]
    for name, label in named:
        best = min((x for x in starts if x['fit'] == name), key=lambda x: float(x['loss']))
        fields = (best['ln_A'], best['n'], float(best['Ea_J_mol']) / 1000, best['loss'], best['condition'])
        lines.append(f"| {label} | {' | '.join(map(fmt, fields))} |")
    lines += ['', 'Якобиан рассчитан в координатах ln k₁₁₀₀, n/10, Eₐ/(10⁴R). '
              'Профиль получен повторной оптимизацией двух свободных коэффициентов при фиксированном Eₐ. '
              'Дискретный диапазон в пределах 1% от минимума отражает близость значений МНК на проверенной сетке. '
              'Доверительный интервал требует отдельной модели шума. [Мультистарты](multistart.csv) · '
              '[Профили функции потерь](energy_profiles.csv) · [Все коэффициенты](coefficients.json)', '']
    individuals = [min((r for r in starts if r['fit'] == f'detailed_{i}'), key=lambda r: float(r['loss']))
                   for i in data['train_ids']]
    constrained_count = sum(row['active_n'] != '0' for row in individuals)
    energies = values(individuals, 'Ea_J_mol') / 1000
    lines += [f'В отдельных подгонках $E_a$ лежит между {fmt(energies.min())} и {fmt(energies.max())} кДж/моль. '
              f'В {constrained_count} из {len(individuals)} подгонок $n$ достиг нижней границы поиска. '
              'Для совместной подгонки удвоение весов двух временных отметок приводит к решению у границы $E_a=0$.', '']
    for name, caption in named[:2]:
        group = [row for row in profiles if row['fit'] == name]
        minimum = min(float(row['loss']) for row in group)
        near = [row for row in group if float(row['loss']) <= 1.01 * minimum]
        energy = values(near, 'Ea_J_mol') / 1000
        lines.append(f'- {caption}. На проверенной сетке в предел 1% попали значения Eₐ от {fmt(energy.min())} до {fmt(energy.max())} кДж/моль.')
    lines += ['', '![Профили и разброс индивидуальных коэффициентов](identifiability.png)', '',
              '## Независимая проверка на CHEMAR', '',
              'В ячейках указаны медиана, 95-й процентиль и максимум по опытам. Для временных ошибок взяты модули. '
              'Конечная температура при 1 мс оценена в пределах термоданных. Для расчётов, достигших границы 6000 K, '
              'таблица показывает число отсутствующих конечных значений.', '',
              '| Подгонка и группа | MAE T на фронте, K | MAE H₂O, моль/м³ | Ошибка t₀.₀₃, % | '
              'Ошибка воспламенения, % | Ошибка конечной T, K | За пределами термоданных |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, caption in [('joint_detailed', 'Совместная CHEMAR'), ('joint_surrogate_diagnostic', 'По суррогату'),
                          (representative.replace('detailed_', 'transfer_'), 'Перенос одного опыта')]:
        for cohort, label in [('sobol', 'Соболь'), ('boundary', 'границы')]:
            group = summary[name, cohort]
            fields = ('front_T_mae_K', 'front_H2O_mae_mol_m3', 'phase_relative_pct', 'ignition_relative_pct', 'final_T_bias_K')
            lines.append(f"| {caption}, {label} | {' | '.join(cell(group, key) for key in fields)} | {group['final_outside_thermo']}/{group['cases']} |")
    counts = [summary['joint_detailed', cohort]['front_cutoff_cases'] for cohort in ('sobol', 'boundary')]
    lines += ['', f'При совместных коэффициентах верхней границы термоданных на выборке фронта достигли '
              f'{counts[0]} опытов Соболя и {counts[1]} граничных опытов. При совпадающей температуре состав брутто-модели '
              'задан стехиометрией и внутренней энергией. Ошибка H₂O при совпадающей температуре, '
              'ошибки H₂ и O₂, а также перенос всех индивидуальных коэффициентов приведены в CSV. '
              '[Сводка](summary.csv) · [Ошибки по опытам](case_errors.csv)', '',
              '![Сравнение совместной подгонки и переноса одного опыта](validation.png)', '',
              '## Роль суррогата', '',
              f"Медиана времени расчёта и извлечения мишеней суррогата составила {fmt(1000 * np.median(values(timers, 'surrogate_preparation_s')))} мс. "
              'Подгонка выполнена отдельно на суррогатных профилях тех же 12 состояний. Её проверка проведена по независимым '
              'траекториям CHEMAR. Сравнение времени с генерацией новых подробных эталонов требует отдельного замера полного цикла. '
              'В этом исследовании использованы готовые эталоны. [Различия входных траекторий](surrogate_inputs.csv)', '']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
