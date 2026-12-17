"""Create the M2.1 report, comparison tables and scientific figures."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_m21_study import OUTPUT, FIELDS, MAJOR, RADICALS, SPECIES, TRAIN_IDS
from chemar_m2_study import describe
from chemar_dataset.storage import read_json
from chemar_independent_evaluate import write_csv


NAMES = {'H2':'H₂', 'O2':'O₂', 'H2O':'H₂O', 'N2':'N₂', 'pressure_Pa':'Давление'}
LABELS = {'M2':'M2', 'M2.1_prediction':'M2.1, прогноз', 'M2.1_1_diagnostic':'M2.1, 1 узел',
          'M2.1_2_diagnostic':'M2.1, 2 узла', 'M2.1_4_diagnostic':'M2.1, 4 узла'}
QUANTITIES = (*MAJOR, *RADICALS)
COLORS = ('#243c4b', '#a6543d', '#267c86', '#6a638e', '#68834b')


def read(name):
    with (OUTPUT / f'{name}.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def fmt(value, digits=4):
    return f'{float(value):.{digits}g}'.replace('.', ',')


def plot_diagnostic(curves):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
    names = ['CHEMAR', 'M2', 'M2.1 · 1 узел', 'M2.1 · 2 узла', 'M2.1 · 4 узла']
    for ax, field in zip(axes.flat, QUANTITIES):
        for i, name in enumerate(names):
            ax.plot(curves['T_diagnostic'], curves['C_diagnostic'][i, :, FIELDS.index(field)],
                    color=COLORS[i], label=name, ls='-' if i < 3 else '--', lw=1.45 if i < 3 else 1.)
        ax.set(title=NAMES.get(field, field), xlabel='T, K', ylabel='C, моль/м³')
        ax.grid(alpha=.16)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Диагностическая геометрия · обучающий опыт {TRAIN_IDS[0]}')
    fig.savefig(OUTPUT / 'figures/diagnostic_phase.png', dpi=165)
    plt.close(fig)


def plot_prediction(curves, controls):
    fig, axes = plt.subplots(len(controls), len(QUANTITIES), figsize=(16, 7.8), layout='constrained')
    for i, key in enumerate(controls):
        temperature = curves[f'T_{key}']
        values = curves[f'C_{key}']
        for j, field in enumerate(QUANTITIES):
            ax = axes[i, j]
            for k, name in enumerate(('CHEMAR', 'M2', 'M2.1, прогноз')):
                ax.plot(temperature, values[k, :, FIELDS.index(field)], color=COLORS[k], label=name, lw=1.3)
            ax.scatter(curves[f'node_T_{key}'][1:-1], curves[f'node_C_{key}'][1:-1, SPECIES.index(field)],
                       s=14, c=COLORS[2], zorder=5)
            ax.grid(alpha=.16)
            if i == 0:
                ax.set_title(NAMES.get(field, field))
            if j == 0:
                ax.set_ylabel(f'Опыт {key}\nC, моль/м³')
            if i == len(controls) - 1:
                ax.set_xlabel('T, K')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / 'figures/predicted_phase.png', dpi=165)
    plt.close(fig)


def plot_errors(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained', sharey=True)
    x = np.arange(len(QUANTITIES))
    for ax, group, label in zip(axes, ('sobol', 'boundary'), ('Точки Соболя', 'Границы')):
        for offset, model, color in ((-.17, 'M2', COLORS[1]), (.17, 'M2.1_prediction', COLORS[2])):
            metrics = [rows[group, model, field, 'nmae_pct'] for field in QUANTITIES]
            central = np.array([m['median'] for m in metrics])
            upper = np.array([m['p95'] for m in metrics])
            ax.bar(x + offset, central, .30, color=color, label=LABELS[model], yerr=[np.zeros(len(x)), upper-central], capsize=2.5)
        ax.set(xticks=x, xticklabels=[NAMES.get(s, s) for s in QUANTITIES], title=label)
        ax.axhline(5, color='.48', linestyle=':', lw=1)
        ax.grid(axis='y', alpha=.16)
    axes[0].set_ylabel('Медианная NMAE и P95, %')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / 'figures/concentration_errors.png', dpi=170)
    plt.close(fig)


def main():
    protocol = read_json(OUTPUT / 'protocol.json')
    selection = read_json(OUTPUT / 'selection.json')
    phase = read('phase_errors')
    peaks = read('radical_peaks')
    audit = read('conservation')
    has_prediction = protocol['predictor_training_size'] > 0
    summary = []
    for scope in ('train', 'sobol', 'boundary', 'test'):
        models = ('M2', *(('M2.1_1_diagnostic', 'M2.1_2_diagnostic', 'M2.1_4_diagnostic') if scope == 'train' else ('M2.1_prediction',)))
        for model in models:
            for name in FIELDS:
                rows = [r for r in phase if r['model'] == model and r['quantity'] == name and scope in (r['split'], r['cohort'])]
                if not rows:
                    continue
                for metric in ('mae', 'rmse', 'max_ae', 'nmae_pct', 'nrmse_pct', 'max_normalized_ae_pct'):
                    summary.append(dict(scope=scope, model=model, quantity=name, metric=metric,
                                        **describe([float(r[metric]) for r in rows])))
    write_csv(OUTPUT / 'summary.csv', summary)
    ix = {(r['scope'], r['model'], r['quantity'], r['metric']):r for r in summary}

    with np.load(OUTPUT / 'control_curves.npz', allow_pickle=False) as examples:
        plot_diagnostic(examples)
        if has_prediction:
            plot_prediction(examples, protocol['controls'])
            plot_errors(ix)

    lines = ['# CHEMAR. Нелинейная фазовая модель M2.1', '',
             'M2.1 сохраняет одну переменную q. Состав линейно интерполируется между соседними узлами, '
             'а вся фазовая траектория состоит из нескольких отрезков. Крайние узлы совпадают с M2. '
             'Температура задаётся сохранением внутренней энергии, давление — уравнением идеального газа. '
             'Между узлами C(T) получается алгебраическим обращением линейного по составу энергетического баланса. '
             'В диагностике и в прогнозе промежуточный состав корректируется минимизацией относительной энтропии '
             'с ограничениями по H, O и внутренней энергии при выбранной температуре. N₂ сохраняется отдельно. '
             'Поскольку массы компонентов согласованы со стехиометрией, атомные балансы обеспечивают и баланс массы. '
             'Вклад исключённых HO₂ и H₂O₂ учтён через полные начальные атомные и энергетический балансы. [Протокол](protocol.json)', '',
             '## Диагностика на 12 известных траекториях', '',
             'Перебраны комбинации из 14 заранее заданных долей температурного подъёма. Для каждого числа узлов '
             'минимизировалась наибольшая из трёх медианных NMAE основных компонентов. В этом разделе узловые составы '
             'получены из тех же известных траекторий, которые оцениваются. Сравнение во всех разделах использует 513 '
             'равномерных точек общей достижимой области абсолютной температуры. Нормировка берётся по максимуму '
             'эталонной концентрации с нижним порогом $10^{-8}$ моль/м³, для давления — 1 Па.', '',
             '| Вариант | Доли подъёма T | H₂, % | O₂, % | H₂O, % | H, % | O, % | OH, % |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for n, name in ((0, 'M2'), (1, 'M2.1_1_diagnostic'), (2, 'M2.1_2_diagnostic'), (4, 'M2.1_4_diagnostic')):
        f = selection['geometry'][str(n)]['fractions'] if n else []
        values = [fmt(ix['train', name, s, 'nmae_pct']['median']) for s in QUANTITIES]
        knots = ' · '.join(map(fmt, f)) or '—'
        lines.append(f"| {LABELS[name]} | {knots} | {' | '.join(values)} |")
    chosen_n = selection['chosen_n']
    verdict = f'Выбран минимальный вариант с числом промежуточных узлов {chosen_n}.' if chosen_n else 'Медианные ошибки каждого варианта превышают заданный порог хотя бы для одного компонента.'
    lines += ['', f'Значения в таблице — медианы по 12 опытам. {verdict} '
              '[Перебор геометрии](geometry_search.csv) · [Критерий выбора](selection.json)', '',
              '![Диагностические фазовые траектории](figures/diagnostic_phase.png)', '']
    if has_prediction:
        cv = next(r for r in read('predictor_cv') if r['selected'] == 'True')
        method = cv['method'].split('_')
        if method[:2] == ['rbf', 'thin']:
            method_name = f'RBF с ядром тонкой пластинки и сглаживанием {fmt(method[-1])}'
        elif method[0] == 'rbf':
            method_name = f'гауссов RBF с полиномиальным хвостом первой степени, epsilon {fmt(method[-2])} и сглаживанием {fmt(method[-1])}'
        else:
            method_name = f'полином степени {method[1]} с регуляризацией {fmt(method[2])}'
        lines += ['## Прогноз на 118 состояниях', '',
                  'По всем 200 траекториям D4 обучен предиктор логарифмов нормированных концентраций выбранного узла. '
                  'Полиномиальные и RBF-регрессии сравнивались на четырёх блоках D4 с раздельным учётом внутренних '
                  f'и граничных состояний. Наименьшую ошибку дал {method_name}. '
                  'При прогнозе используются начальное состояние и UV-термодинамика. '
                  'Все прогнозные узлы построены до чтения подробных проверочных траекторий. '
                  '[Перекрёстная проверка](predictor_cv.csv) · [Сохранённый предиктор](predictor.joblib)', '',
                  '| Проверка | Модель | H₂, % | O₂, % | H₂O, % | H, % | O, % | OH, % | Давление, % |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for group, label in [('sobol', '100 точек Соболя'), ('boundary', '18 граничных')]:
            for name in ('M2', 'M2.1_prediction'):
                values = [fmt(ix[group, name, field, 'nmae_pct']['median']) for field in (*QUANTITIES, 'pressure_Pa')]
                lines.append(f"| {label} | {LABELS[name]} | {' | '.join(values)} |")
        worst = max(ix['test', 'M2.1_prediction', field, 'nmae_pct']['max'] for field in MAJOR)
        lines += ['', f'Наибольшая NMAE среди трёх основных компонентов и всех 118 опытов составила {fmt(worst)}%. '
                  '[MAE, RMSE, P95 и максимумы](summary.csv) · [Ошибки по опытам](phase_errors.csv) · [Составы узлов](nodes.csv)', '',
                  '![Фазовые диаграммы на проверочных состояниях](figures/predicted_phase.png)', '',
                  '![Распределение нормированных ошибок](figures/concentration_errors.png)', '',
                  '## Пики радикалов', '',
                  'Амплитудная ошибка нормирована на эталонный максимум по всей траектории. Внутренние максимумы '
                  'и число локальных пиков с выраженностью от 1% эталонного максимума записаны отдельно. '
                  '[Амплитуды и температуры пиков](radical_peaks.csv)', '',
                  '| Радикал | Внутренний максимум CHEMAR | M2 | M2.1 | Медианная ошибка амплитуды M2, % | M2.1, % | Ошибка T пика M2.1, K |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for radical in RADICALS:
            m2, m21 = ([r for r in peaks if r['split'] == 'test' and r['species'] == radical and r['model'] == name]
                        for name in ('M2', 'M2.1_prediction'))
            count = lambda rows, key:sum(r[key] == 'True' for r in rows)
            fields = (count(m2, 'reference_interior'), count(m2, 'prediction_interior'), count(m21, 'prediction_interior'))
            error = [fmt(np.median([abs(float(r['amplitude_error_pct'])) for r in group])) for group in (m2, m21)]
            temperature = [abs(float(r['prediction_T_K']) - float(r['reference_T_K'])) for r in m21
                           if r['prediction_interior'] == 'True' and r['reference_interior'] == 'True']
            error.append(fmt(np.median(temperature)) if temperature else '—')
            lines.append(f"| {radical} | {' | '.join(map(str, fields))} | {' | '.join(error)} |")
        cost = read('time_cost')
        lines += ['', '## Стоимость фазового расчёта', '',
                  'Медианы парного локального замера на 118 состояниях. UV-расчёт общий. Для выборки 513 температур '
                  'использована медиана пяти повторов. Загрузка предиктора и поиск конфигурации выполнены один раз.', '',
                  '| Модель | UV, мс | Прогноз и проекция, мс | Выборка 513 температур, мс | Полное время, мс |',
                  '|---|---:|---:|---:|---:|']
        for name in ('M2', 'M2.1_prediction'):
            block = [r for r in cost if r['model'] == name]
            medians = [fmt(1000 * np.median([float(r[key]) for r in block]))
                       for key in ('equilibrium_s', 'predictor_and_projection_s', 'phase_513_s', 'total_s')]
            lines.append(f"| {LABELS[name]} | {' | '.join(medians)} |")
        lines += ['', '[Парные замеры](time_cost.csv)', '']
    errors = [fmt(max(float(r[field]) for r in audit)) for field in ('mass_rel', 'elements_rel', 'energy_rel', 'inverse_delta_mol_m3')]
    lines += ['## Аудит', '', f'Максимальные относительные невязки массы, элементов и внутренней энергии составили '
              f'{errors[0]}, {errors[1]} и {errors[2]}. Максимальная разность состава после прямого и обратного '
              f'перехода между q и T составила {errors[3]} моль/м³. Проверены узлы и промежуточные точки каждого '
              'отрезка, монотонность температуры и неотрицательность концентраций. '
              'Начальное и конечное состояния сохранены. [Балансы по опытам](conservation.csv)', '',
              '## Воспроизведение', '', '```powershell', 'python scripts/chemar_m21_study.py',
              'python scripts/chemar_m21_report.py', '```', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
