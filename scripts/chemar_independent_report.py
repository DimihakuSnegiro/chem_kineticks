"""Generate the Russian report and comparison plots for a completed holdout."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


GROUPS = ('sobol', 'boundary')
COLORS = {'sobol': '#176676', 'boundary': '#b74c36'}
LABELS = {'sobol': 'Соболь', 'boundary': 'Границы'}


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value):
    if value is None or value == '':
        return '—'
    value = float(value)
    if value == 0:
        return '0'
    return f'{value:.4g}'.replace('.', ',')


def table_cells(metric):
    return ' | '.join(number(metric[key]) for key in ('median_absolute', 'rmse', 'mae', 'p95_absolute', 'max_absolute'))


def design_plot(path, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.8), layout='constrained')
    pairs = [('temperature_K', 'density_kg_m3', 'T₀, K', 'ρ₀, кг/м³'),
             ('temperature_K', 'equivalence_ratio', 'T₀, K', 'φ'),
             ('density_kg_m3', 'equivalence_ratio', 'ρ₀, кг/м³', 'φ')]
    for ax, (x, y, xlabel, ylabel) in zip(axes, pairs):
        for group in GROUPS:
            points = [r for r in rows if r['group'] == group]
            ax.scatter([float(r[x]) for r in points], [float(r[y]) for r in points],
                       color=COLORS[group], marker='o' if group == 'sobol' else 's',
                       alpha=.7, s=22, label=LABELS[group])
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.17)
    axes[0].legend(frameon=False, loc='upper center', fontsize=9)
    fig.savefig(path, dpi=168)
    plt.close(fig)


def error_plot(path, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), layout='constrained')
    for ax, key, ylabel in zip(axes, ('front_T_mae_K', 'front_H2O_mae_pct_peak', 'ignition_error_percent'),
                               ('MAE температуры на фронте, K', 'MAE H₂O на фронте, % пика', 'Ошибка задержки, %')):
        for group in GROUPS:
            selected = [r for r in rows if r['group'] == group and r[key] != '']
            ax.scatter([float(r['temperature_K']) for r in selected], [float(r[key]) for r in selected],
                       color=COLORS[group], alpha=.7, marker='o' if group == 'sobol' else 's', s=21, label=LABELS[group])
        if key == 'ignition_error_percent':
            ax.axhline(0, color='#404b58', lw=.8)
        ax.set(xlabel='T₀, K', ylabel=ylabel)
        ax.grid(alpha=.17)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=168)
    plt.close(fig)


def front_plot(path, rows, curves):
    data = curves['front_pairs']
    columns = list(curves['columns'])
    sobol = sorted((i for i, r in enumerate(rows) if r['group'] == 'sobol'), key=lambda i: float(rows[i]['front_T_mae_K']))
    boundary = [i for i, r in enumerate(rows) if r['group'] == 'boundary']
    indexes = [sobol[len(sobol)//2], sobol[-1], max(boundary, key=lambda i: float(rows[i]['front_T_mae_K']))]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6), layout='constrained')
    for i, (ax_t, ax_water) in zip(indexes, axes.T):
        case = rows[i]
        period = data[i, :, 0] * 1e6
        for ax, col in ((ax_t, 1), (ax_water, columns.index('c_H2O_mol_m3'))):
            ax.plot(period, data[i, :, col], color='#182536', lw=2, label='CHEMAR')
            ax.plot(period, data[i, :, len(columns) + col - 1], color='#167782', ls='--', lw=1.7, label='Baseline')
            ax.grid(alpha=.17)
        ax_t.set_title(f"{LABELS[case['group']]} · опыт {case['experiment_id']}")
        ax_water.set_xlabel('Время, мкс')
    axes[0, 0].set_ylabel('Температура, K')
    axes[1, 0].set_ylabel('H₂O, моль/м³')
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=168)
    plt.close(fig)


def diagnostics_plot(path, rows, timing, limits):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout='constrained')
    for group in GROUPS:
        vals = [r for r in rows if r['group'] == group]
        axes[0].scatter([max(float(row['between_energy_scaled']), 1e-17) for row in vals],
                        [max(float(row['between_eos_tolerance_utilization']), 1e-8) for row in vals],
                        color=COLORS[group], s=21, alpha=.62, label=LABELS[group])
    axes[0].set(xscale='log', yscale='log', xlabel='Нормированная невязка энергии', ylabel='Невязка EOS / допуск')
    axes[0].axvline(limits['energy_scaled'], color='#646c77', ls=':')
    axes[0].axhline(1, color='#646c77', ls=':')
    axes[0].legend(frameon=False, fontsize=9)
    index = np.arange(len(timing))
    for i, field, color, label in ((-.19, 'chemar_total_s', '#ad4936', 'CHEMAR'),
                                  (.19, 'baseline_total_median_s', '#176676', 'Baseline')):
        axes[1].bar(index + i, [float(row[field]) for row in timing], .36, color=color, label=label)
    axes[1].set(yscale='log', xlabel='Опыт', ylabel='Время с общей выгрузкой, с',
                xticks=index, xticklabels=[r['experiment_id'] for r in timing])
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(alpha=.16)
    fig.savefig(path, dpi=168)
    plt.close(fig)


def make_report(path, design, ev, references, metric_rows, case_rows):
    lookup = {(r['group'], r['window'], r['quantity'], r['units']): r for r in metric_rows}
    headings = '| Набор и величина | Медиана абс. ошибки | RMSE | MAE | P95 абс. ошибки | Макс. абс. ошибка |'
    separator = '|---|---:|---:|---:|---:|---:|'
    disk = design['disk_preflight']
    results = [
        '# CHEMAR. Независимая проверка замороженной baseline', '',
        'Проверен зафиксированный вариант с табличным тепловыделением, восьмикомпонентной диссоциацией и локальной поправкой часов. '
        'Параметры, термобаза, кинетика детального решателя и границы действия поправки взяты из замороженных файлов. '
        'Все прогнозы получены из начального состояния. Подбор и калибровка на этой выборке не выполнялись.', '',
        '## Выборка и эталон', '',
        f"Выбраны **{design['sobol_count']}** первых уникальных точек из перемешанного блока Соболя из {design['sobol_block']} точек "
        f"с seed {design['seed']}. Дополнительно рассчитаны **{design['boundary_count']}** новых граничных состояний "
        '(6 центров граней и 12 середин рёбер). Они анализируются отдельно. Восемь уже рассчитанных вершин области в новую выборку не входят. '
        'Обрезание блока до 100 точек означает, что свойство точного баланса полного блока здесь не предполагается. '
        '[Документация метода Соболя](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html#notes)', '',
        f"Совпадений среди {design['prior_unique_states']} уникальных архивных состояний не найдено. "
        f"Порог совпадения составлял {number(design['duplicate_tolerance_normalized'])} в нормированной метрике L∞. "
        f"Минимальное расстояние до архива составило {number(design['minimum_distance_to_prior_normalized'])}. "
        '[Начальные состояния](independent_design.csv) · [Источники проверки пересечений](independent_design.json)', '',
        'Детальный CHEMAR интегрировал каждую траекторию до 1 мс при `rtol=1e-8`, `atol=1e-13 моль/м³`, '
        'нормированном допуске Ньютона `1e-3` и максимальном шаге `1e-6 с`. '
        f"Завершились {references['serial']['status_counts']['success'] + references['parallel']['status_counts']['success']} расчётов. "
        f"Перед запуском было {number(disk['free_bytes_before']/1e9)} ГБ свободно при прогнозе {number(disk['estimate_bytes']/1e9)} ГБ "
        f"и выделенном бюджете {number(disk['budget_bytes']/1e9)} ГБ. После генерации осталось {number(references['free_bytes_after']/1e9)} ГБ. "
        'Серия на 10 000 опытов не запускалась.', '',
        '![Распределение независимых состояний и граничных точек](design.png)', '',
        '## Сравнительные ошибки', '',
        'Для каждой траектории модель и CHEMAR интерполированы в одинаковые физические моменты. '
        'На всём интервале использованы 4097 равномерных моментов, на фронте между 10% и 90% подъёма температуры CHEMAR — 1025. '
        'Каждый опыт имеет одинаковый вес в своей группе. Медиана и P95 относятся к абсолютным ошибкам выборки. '
        'Максимум температуры, давления и концентраций вычислен на объединении исходных сеток, где достигается максимум разности '
        'кусочно-линейных кривых. Для относительных концентраций знаменатель — пик CHEMAR данного вещества и опыта с нижним пределом 1e-8 моль/м³. '
        'Задержка — первое достижение T₀+400 K. [Полная таблица для всех восьми веществ и давления](comparative_metrics.csv) · [Ошибки по опытам](per_experiment.csv)', '',
        headings, separator,
    ]
    for group in GROUPS:
        for label, window, quantity, unit in (
                ('T на фронте, K', 'front_10_90', 'temperature', 'K'),
                ('H₂O на фронте, % пика', 'front_10_90', 'H2O', '% reference peak'),
                ('T на всём интервале, K', 'full', 'temperature', 'K'),
                ('T при 1 мс, K', 'terminal', 'temperature', 'K'),
                ('задержка, мкс', 'ignition_T0_plus_400', 'ignition_delay', 'us'),
                ('задержка, %', 'ignition_T0_plus_400', 'ignition_delay', '% reference delay')):
            m = lookup.get((group, window, quantity, unit))
            if m:
                results.append(f'| {LABELS[group]} · {label} | {table_cells(m)} |')
    results += ['', '### Концентрации на фронте в процентах от пика CHEMAR', '', headings, separator]
    species = ('H2', 'OH', 'H2O', 'O2', 'H2O2', 'HO2', 'H', 'O')
    for group in GROUPS:
        for name in species:
            m = lookup[group, 'front_10_90', name, '% reference peak']
            results.append(f'| {LABELS[group]} · {name} | {table_cells(m)} |')
    results += ['']
    for group in GROUPS:
        subset = [r for r in case_rows if r['group'] == group]
        worst = max(subset, key=lambda row: float(row['front_T_mae_K']))
        count = ev['cohorts'][group]
        active = sum(float(row['shift_s']) != 0 for row in subset)
        results.append(f"**{LABELS[group]}.** Парная задержка доступна для {count['with_ignition_pair']} из {count['cases']} опытов. "
                       f"Наиболее высокая MAE температуры на фронте у опыта {worst['experiment_id']}: "
                       f"{number(worst['front_T_mae_K'])} K при T₀={number(worst['temperature_K'])} K, "
                       f"ρ₀={number(worst['density_kg_m3'])} кг/м³, φ={number(worst['equivalence_ratio'])}. "
                       f'Локальная поправка включилась в {active} опытах.')
        results.append('')
    results += ['![Ошибки по начальной температуре](errors.png)', '',
                '![Температура и вода на фронте для показательных опытов](fronts.png)', '',
                '## Физические инварианты между узлами', '',
                'Проверены узлы baseline и по 31 внутренней точке каждого интервала фактически используемой линейной интерполяции '
                'по времени. Нормировки и допуски для массы, H/O, энергии и уравнения состояния взяты из проверки CHEMAR. '
                'Максимум по энергии здесь относится к проверенным точкам. Положительность и линейные балансы следуют также из линейности интерполяции, '
                'если они выполнены в соседних узлах. Энергия и уравнение состояния нелинейны по температуре и составу. '
                '[Проверки по опытам](physical_invariants.csv)', '',
                '| Величина | Допуск | Соболь, максимум между узлами | Границы, максимум между узлами | Прошли Соболь / границы |',
                '|---|---:|---:|---:|---:|']
    audit = ev['physical_audit']
    for key, label, limit, flag in (
            ('mass_rel', 'Относительная невязка массы', '1e-8', 'mass_rel'),
            ('H_scaled', 'Нормированная невязка атомов H', '1e-8', 'H_scaled'),
            ('O_scaled', 'Нормированная невязка атомов O', '1e-8', 'O_scaled'),
            ('energy_scaled', 'Нормированная невязка внутренней энергии', '1e-9', 'energy_scaled'),
            ('eos_tolerance_utilization', 'Невязка EOS / допуск', '1', 'eos')):
        x, y = (audit[g]['maxima']['between_' + key] for g in GROUPS)
        nx, ny = (f"{audit[g]['passed'][flag]}/{audit[g]['cases']}" for g in GROUPS)
        results.append(f'| {label} | {limit} | {number(x)} | {number(y)} | {nx} / {ny} |')
    total = sum(audit[g]['total_sampled_between_nodes'] for g in GROUPS)
    failed = {key: sum(audit[g]['cases']-audit[g]['passed'][key] for g in GROUPS) for key in ('energy_scaled', 'eos')}
    node_energy = max(audit[g]['maxima']['node_energy_scaled'] for g in GROUPS)
    node_eos_ratio = max(audit[g]['maxima']['node_eos_tolerance_utilization'] for g in GROUPS)
    results += ['', f'Проверено {total} внутренних состояний. '
                f"По энергии не уложились в допуск {failed['energy_scaled']} из 118 опытов, по EOS — {failed['eos']} из 118. "
                f'В самих узлах максимальная нормированная невязка энергии составила {number(node_energy)}, '
                f'а отношение невязки EOS к допуску — {number(node_eos_ratio)}. '
                'Проверка измеряет поведение замороженного интерполянта. После интерполяции состояния повторно не проектировались на балансы.', '',
                '## Время работы', '',
                'Восемь заранее выбранных состояний Соболя рассчитаны последовательно на одном компьютере. '
                'Обе модели выдают одинаковый набор T, P и восьми концентраций на общей сетке из 2049 моментов до 1 мс. '
                'Время CHEMAR включает запуск процесса, обязательную запись его штатного CSV и приведение к общему формату. '
                'Для прогноза baseline взята медиана трёх замеров после однократного чтения зафиксированных коэффициентов. '
                'Подготовка графиков и проверки физических инвариантов в замер не входят. [Замеры по опытам](timing.csv)', '']
    speed = ev['benchmark']
    results += ['| Метрика времени | Медиана |', '|---|---:|',
                f"| CHEMAR, штатный расчёт и общий CSV | {number(speed['detailed_total_median_s'])} с |",
                f"| Baseline, прогноз и общий CSV | {number(speed['surrogate_total_median_s'])} с |",
                f"| Парное отношение времени CHEMAR к baseline | {number(speed['paired_speedup_median'])}× |", '',
                '![Невязки между узлами и время работы](diagnostics.png)', '',
                '## Воспроизведение', '',
                '~~~powershell', 'python scripts/chemar_independent_reference.py',
                'python scripts/chemar_independent_evaluate.py', 'python scripts/chemar_independent_report.py', '~~~', '',
                '[Паспорт baseline](../../models/chemar_baseline_v1.json) · [Полный журнал оценки](evaluation.json) · [Узлы baseline и профили фронта](baseline_and_front_curves.npz)', '']
    path.write_text('\n'.join(results), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('output/dataset_chemar_independent_v1'))
    args = parser.parse_args()
    root = args.run
    design = read_json(root / 'independent_design.json')
    eval_report = read_json(root / 'evaluation.json')
    references = read_json(root / 'reference_results.json')
    case_rows = read_csv(root / 'per_experiment.csv')
    metric_rows = read_csv(root / 'comparative_metrics.csv')
    design_plot(root / 'design.png', case_rows)
    error_plot(root / 'errors.png', case_rows)
    with np.load(root / 'baseline_and_front_curves.npz') as curves:
        front_plot(root / 'fronts.png', case_rows, curves)
    diagnostics_plot(root / 'diagnostics.png', read_csv(root / 'physical_invariants.csv'),
                     read_csv(root / 'timing.csv'), eval_report['physical_limits'])
    make_report(root / 'REPORT.md', design, eval_report, references, metric_rows, case_rows)


if __name__ == '__main__':
    main()
