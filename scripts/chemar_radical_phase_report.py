"""Render the equilibrium and thermal-clock results from the saved CHEMAR study."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_radical_equilibrium import OUTPUT
from chemar_dataset.storage import read_json


def read(name):
    with (OUTPUT / f'{name}.csv').open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def fmt(value, digits=4):
    return f'{float(value):.{digits}g}'.replace('.', ',')


def plot(equilibrium, contributions, clock):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    labels = [r['subset'] for r in equilibrium if r['subset'] != 'full8']
    errors = [float(r['T_mae_K']) for r in equilibrium if r['subset'] != 'full8']
    axes[0].barh(labels[::-1], errors[::-1], color='#277681')
    axes[0].set(xlabel='MAE равновесной температуры, K', xscale='log')
    species = [r['radical'] for r in contributions]
    axes[1].bar(species, [float(r['shapley_mean_K']) for r in contributions], color='#486f50')
    axes[1].set(ylabel='Средний вклад в снижение температуры, K')
    for ax in axes:
        ax.grid(axis='x' if ax == axes[0] else 'y', alpha=.17)
    fig.savefig(OUTPUT / 'radical_equilibrium.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained', sharey=True)
    for ax, group, title in zip(axes, ('sobol', 'boundary'), ('Точки Соболя', 'Границы')):
        series = [[float(r['front_T_mae_K']) for r in clock if r['model'] == key and r['group'] == group]
                  for key in ('frozen_gp', 'clock_best', 'clock_frozen_phase')]
        ax.boxplot(series)
        ax.set_xticks([1, 2, 3], ['Прежний GP', 'Новые отметки', 'GP + интервалы'])
        ax.set(title=title, yscale='log')
        ax.grid(axis='y', alpha=.17)
    axes[0].set_ylabel('MAE температуры на фронте, K')
    fig.savefig(OUTPUT / 'phase_comparison.png', dpi=170)
    plt.close(fig)


def main():
    equilibrium = [row for row in read('equilibrium_summary') if row['cohort'] == 'all']
    attribution = read('radical_contributions')
    scalar = {(r['model'], r['cohort']):r for r in read('phase_scalar_summary')}
    clocks = {(r['method'], r['group']):r for r in read('phase_clock_summary')}
    clock_cases = read('phase_clock_cases')
    physical = read('phase_physical_audit')
    cv = read_json(OUTPUT / 'phase_cv.json')
    checks = read_json(OUTPUT / 'phase_checks.json')
    plot(equilibrium, attribution, clock_cases)
    lines = ['# CHEMAR. Влияние OH, H и O на равновесие и фазу фронта', '',
             '## UV-равновесие', '',
             'На 118 прежних состояниях решено равновесие при фиксированных начальных объёме, внутренней энергии и '
             'элементном составе для всех восьми комбинаций OH, H и O поверх базового набора H₂, O₂, H₂O. Контроль '
             'включает весь набор CHEMAR. Конечное состояние CHEMAR при 1 мс служит эталоном. '
             '[Определение UV-равновесия](https://cantera.org/stable/userguide/python-tutorial.html)', '',
             '| Добавленные вещества | MAE T, K | Среднее снижение T от трёхкомпонентного случая, K | Смещение H₂O, моль/м³ |',
             '|---|---:|---:|---:|']
    for r in equilibrium:
        label = {'base':'Базовые три вещества', 'full8':'OH + H + O + HO₂ + H₂O₂'}.get(r['subset'], r['subset'].replace('+', ' + '))
        lines.append(f"| {label} | {fmt(r['T_mae_K'], 6)} | {fmt(r['T_drop_mean_K'], 6)} | {fmt(r['H2O_bias_mol_m3'], 6)} |")
    lines += ['', 'Эффекты добавления радикалов зависят от состава подмножества. Вклад Шепли усредняет предельное изменение '
              'по всем шести порядкам добавления, и сумма вкладов равна снижению температуры от добавления всех трёх.', '',
              '| Радикал | Добавлен первым, K | Добавлен последним, K | Средний вклад Шепли, K |', '|---|---:|---:|---:|']
    for row in attribution:
        lines.append(f"| {row['radical']} | {fmt(row['alone_mean_K'])} | {fmt(row['add_last_mean_K'])} | {fmt(row['shapley_mean_K'])} |")
    lines += ['', '[Равновесие по опытам](equilibrium_cases.csv) · [Сводка](equilibrium_summary.csv) · '
              '[Разложение вкладов](radical_contribution_cases.csv)', '', '![Эффекты состава](radical_equilibrium.png)', '',
              '## Фазовая модель', '',
              'На 200 траекториях D4 при rtol=10⁻⁹ обучены две регрессии. Первая предсказывает ln(t₀.₀₃), вторая — '
              f"логарифмы положительных интервалов между {checks['thermal_clock_nodes']} отметками q от 0,03 до 0,999. "
              'Для обеих использованы полиномиальный тренд и анизотропное гауссово ядро. Времена суммируются и '
              'интерполируются монотонным кубическим интерполянтом. Равновесные температуры и концентрации радикалов '
              'проверены как дополнительные признаки, рассчитываемые из начального состояния. На четырёх обучающих '
              'блоках лучшую сбалансированную ошибку дал вариант с T₀, ρ₀ и φ для обеих регрессий. '
              'Оценки внутренних и граничных обучающих состояний получили равный вес. [Результаты перекрёстной проверки](phase_cv.json)', '',
              '| Предиктор t₀.₀₃ | RMSE CV, внутренние / границы, нс | RMSE тест, Соболь / границы, нс |', '|---|---:|---:|']
    labels = {'frozen_gp':'Прежний GP', 'scalar_best':'Выбранная по CV модель', 'scalar_uv_temperature':'С температурой UV',
              'scalar_radicals':'С долями OH, H и O', 'scalar_uv_and_radicals':'С температурой UV и долями радикалов'}
    for name, caption in labels.items():
        pick = cv['frozen_gp_cv'] if name == 'frozen_gp' else cv['selection'][name]
        verify = ' / '.join(fmt(scalar[name, group]['rmse']) for group in ('sobol', 'boundary'))
        lines.append(f"| {caption} | {fmt(pick['scalar_interior_rmse_ns'])} / {fmt(pick['scalar_boundary_rmse_ns'])} | {verify} |")
    lines += ['', 'На тесте вариант с долями радикалов дал меньший RMSE t₀.₀₃ в граничной группе по сравнению с '
              'прежним GP и с регрессией на T₀, ρ₀ и φ. При добавлении долей к регрессии сбалансированный RMSE на '
              'перекрёстной проверке вырос. Улучшение типичного профиля связано с предсказанием длительностей между '
              'отметками, тогда как скалярный t₀.₀₃ выбранной по CV модели на независимом тесте уступил прежнему GP. '
              '[Ошибки t₀.₀₃ по опытам](phase_scalar_cases.csv)', '',
              '| Траектория | Группа | Медиана MAE T, K | P95 MAE T, K | Максимум MAE T, K | Медиана нормированной MAE H₂O, % |',
              '|---|---|---:|---:|---:|---:|']
    for key, label in [('frozen_gp', 'Прежний GP и исходные интервалы'), ('clock_best', 'Новые t₀.₀₃ и интервалы, выбор по CV'),
                       ('clock_frozen_phase', 'Прежний GP и новые интервалы, диагностика')]:
        for group, caption in [('sobol', 'Соболь'), ('boundary', 'Границы')]:
            r = clocks[key, group]
            values = [r[f'front_T_mae_K_{k}'] for k in ('median', 'p95', 'max')]
            lines.append(f"| {label} | {caption} | {' | '.join(fmt(v) for v in values)} | {fmt(r['front_H2O_mae_pct_median'])} |")
    lines += ['', 'Гибрид с прежним GP и новыми интервалами оценён дополнительно для проверки вклада временной сетки. '
              'Независимые траектории использованы для оценки, коэффициенты обучены на D4. '
              '[Сводка профилей](phase_clock_summary.csv) · [Профили по опытам](phase_clock_cases.csv)', '',
              '![Ошибки температуры по группам](phase_comparison.png)', '',
              '## Физические проверки', '',
              'Конечные температуры и составы на всех 118 состояниях побитово совпали у прежней модели '
              'и новых временных вариантов. Проекция состава и равновесные состояния взяты из замороженного суррогата. '
              'Проверка между узлами выявляет прежние невязки линейной интерполяции. В таблице приведены максимумы по опытам.', '',
              '| Траектория | Масса, относит. | H, норм. | O, норм. | Энергия, норм. | Давление по уравнению состояния, относит. |',
              '|---|---:|---:|---:|---:|---:|']
    for key, label in [('frozen_gp', 'Прежний GP'), ('clock_best', 'Новые отметки'), ('clock_frozen_phase', 'GP и новые интервалы')]:
        group = [row for row in physical if row['model'] == key]
        fields = ('mass_rel', 'H_scaled', 'O_scaled', 'energy_scaled', 'eos_rel')
        values = [fmt(max(float(row[f'between_{field}']) for row in group)) for field in fields]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += ['', 'Максимальные межузловые невязки энергии и уравнения состояния превышают допуски прежнего аудита. '
              'При замене времени их значения совпадают с прежней моделью.', '',
              '[Проверка физических инвариантов](phase_physical_audit.csv) · [Сохранённая фазовая модель](phase_model.joblib)', '',
              '## Воспроизведение', '', '```powershell', 'python scripts/chemar_radical_equilibrium.py',
              'python scripts/chemar_radical_phase.py', 'python scripts/chemar_radical_phase_report.py', '```', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
