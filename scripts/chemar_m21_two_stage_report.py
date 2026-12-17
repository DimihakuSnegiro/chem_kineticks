"""Render the CHEMAR M2.1 two-stage kinetic comparison."""

import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_m21_two_stage_study import OUTPUT, FIELDS
from chemar_m21_inverse_report import stats
from chemar_independent_evaluate import write_csv
from chemar_dataset.storage import read_json


LABELS = {'current':'Текущее замыкание', 'split_old_rate':'Новая индукция, прежняя скорость',
          'split_arrhenius':'Новая индукция, Аррениус при тепловыделении', 'split_selected':'Новая индукция и тепловой закон',
          'split_oracle_anchor':'Эталонная отметка, новый тепловой закон'}
COLORS = ('#273e4c', '#ae523e', '#247d82', '#75639d')


def read(name):
    with (OUTPUT / f'{name}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def fmt(value, digits=4):
    return '—' if value is None else f'{float(value):.{digits}g}'.replace('.', ',')


def make_summary(rows):
    metrics = ['front_T_K_mae', 't03_error_pct', 'ignition_error_pct', 'front_width_error_pct',
               'terminal_T_K_error', 'equilibrium_T_K_error']
    metrics += [f'{prefix}_{field}_{suffix}' for field in FIELDS for prefix, suffix in
                (('front', 'mae'), ('front', 'nmae_pct'), ('terminal', 'error'), ('equilibrium', 'error'))]
    summary = []
    for name in LABELS:
        for group in ('train', 'sobol', 'boundary', 'all_holdout'):
            subset = [r for r in rows if r['model'] == name and (r['cohort'] == group or
                      (group == 'all_holdout' and r['cohort'] in ('sobol', 'boundary')))]
            for key in metrics:
                values = [float(r[key]) for r in subset if r[key] != '']
                summary.append(dict(model=name, cohort=group, metric=key, excluded=len(subset) - len(values), **stats(values)))
    return summary


def figures(protocol, rows, data):
    fig, axes = plt.subplots(1, len(protocol['controls']), figsize=(13, 4), layout='constrained', sharey=True)
    names = ['CHEMAR', 'Текущее', 'Двухстадийное', 'С эталонной индукцией']
    for ax, case in zip(axes, protocol['controls']):
        marks = data[f'marks_{case}'] * 1e6
        time = data[f'time_{case}'] * 1e6
        values = data[f'values_{case}']
        for i, name in enumerate(names):
            ax.plot(time, values[i, :, 0], color=COLORS[i], label=name, lw=1.3, ls='--' if i == 3 else '-')
        ax.set(title=f'Опыт {case}', xlabel='Время, мкс', xlim=(.65 * marks[0], marks[-1] * 1.33))
        ax.axvspan(marks[0], marks[-1], color='0.93', zorder=-1)
        ax.grid(alpha=.17)
    axes[0].set_ylabel('Температура, K')
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / 'figures/temperature_fronts.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout='constrained')
    case = protocol['controls'][1]
    time = data[f'time_{case}'] * 1e6
    marks = data[f'marks_{case}'] * 1e6
    for field, label, ax in zip(('H2','O2','H2O','H','O','OH'), ('H₂','O₂','H₂O','H','O','OH'), axes.flat):
        for i, name in enumerate(names):
            values = data[f'values_{case}'][i, :, 1 + FIELDS.index(field)]
            ax.plot(time, values, color=COLORS[i], label=name, lw=1.3, ls='--' if i == 3 else '-')
        ax.set(title=label, xlabel='Время, мкс', ylabel='C, моль/м³', xlim=(.65 * marks[0], marks[-1] * 1.33))
        ax.axvspan(marks[0], marks[-1], color='0.93', zorder=-1)
        ax.grid(alpha=.17)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f'Опыт {case}')
    fig.savefig(OUTPUT / 'figures/concentrations.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout='constrained', sharey=True)
    for ax, group, title in zip(axes, ('sobol', 'boundary'), ('Точки Соболя', 'Границы')):
        order = ('current', 'split_old_rate', 'split_arrhenius', 'split_selected', 'split_oracle_anchor')
        values = [[float(r['front_T_K_mae']) for r in rows if r['cohort'] == group and r['model'] == name] for name in order]
        ax.boxplot(values)
        ax.set_xticks(np.arange(1, len(order) + 1), ['Текущее', 'Только\nиндукция', 'Аррениус\nпосле индукции',
                      'Новый\nзакон', 'Эталонная\nиндукция'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.17)
    axes[0].set_ylabel('MAE температуры на фронте, K')
    fig.savefig(OUTPUT / 'figures/errors.png', dpi=170)
    plt.close(fig)


def main():
    protocol, fit = (read_json(OUTPUT / f'{name}.json') for name in ('protocol', 'model'))
    rows, time, audit, grid = (read(name) for name in ('case_errors', 'time_cost', 'conservation', 'grid_check'))
    select_i = next(r for r in read('induction_cv') if r['selected'] == 'True')
    select_h = next(r for r in read('heat_cv') if r['selected'] == 'True')
    arrhenius = next(r for r in read('heat_cv') if r['family'] == 'arrhenius')
    summary = make_summary(rows)
    write_csv(OUTPUT / 'summary.csv', summary)
    ix = {(r['model'], r['cohort'], r['metric']):r for r in summary}

    def med(name, group, field):
        return ix[name, group, field]['median']

    with np.load(OUTPUT / 'control_curves.npz', allow_pickle=False) as data:
        figures(protocol, rows, data)
    lines = ['# CHEMAR. Раздельная индукция и тепловыделение для M2.1', '',
             'Использована замороженная M2.1 с одним узлом на 46% подъёма температуры. '
             'Подбор и выбор моделей выполнены на тех же 12 траекториях D4. Для каждого кандидата выполнялось '
             'исключение по одному обучающему состоянию. Затем обе стадии обучены по всем 12 траекториям. '
             'Прогноз по 100 точкам Соболя и 18 граничным состояниям сформирован до чтения подробных '
             'проверочных траекторий. Для сравнения восстановлено текущее совместное замыкание M2.1. '
             '[Конфигурация и контрольные суммы](protocol.json)', '',
             '## Модель часов', '',
             'Использована координата $s=(T(q)-T_0)/(T_{UV}-T_0)$, однозначно связанная с прежней фазовой переменной q. '
             'Состав, энергия, фазовые узлы и конечное состояние берутся из прежней геометрии. '
             'Граница стадий соответствует $s_a=0{,}03$. Время начала фронта $\tau=t(s_a)$ определяется '
             'по начальным условиям. [Определение индукционного периода IUPAC](https://goldbook.iupac.org/terms/view/I03019)', '',
             'До отметки используется $s(t)=s_a(t/\tau)^{1/\eta}$. '
             f'По докритическим температурным точкам получено $\eta={fmt(fit["early_exponent"], 6)}$. '
             'Для $\ln\tau$ выбрана регрессия с базисом $(1,x_T,x_\rho,x_\phi,x_T^2,x_T x_\rho,x_T x_\phi)$, '
             'где $x_T=-10^4(1/T_0-1/1100)$, $x_\rho=\ln(\rho_0/0{,}18)/0{,}17$ и $x_\phi=\ln(\phi)/0{,}2$. '
             f'RMSE отметки по исключённым состояниям составила {fmt(select_i["rmse_ns"])} нс. '
             '[Сравнение регрессий индукции](induction_cv.csv)', '',
             'После отметки выбран положительный закон для $z=-\ln(1-s)$', '',
             '$$\frac{dz}{dt}=\exp\left[\sum_{j=0}^{4} b_j\,\mathcal T_j(v)+a^\mathsf{T}x+(2s-1)d^\mathsf{T}x\right],\qquad '
             'v=2\frac{\ln(s/s_a)}{\ln(0.995/s_a)}-1.$$','',
             'Здесь $\mathcal T_j$ — полиномы Чебышёва. Обучение использует логарифмы $\Delta z/\Delta t$ '
             'между температурными отметками. Сравнивались Аррениус после индукции, полиномиальные и сплайновые законы. '
             'Скорость $dz/dt$ после $s=0{,}995$ фиксируется на её значении в этой точке. Для прежней фазовой переменной '
             'это эквивалентно $dq/dt=(1-s)\,(dz/dt)/(ds/dq)$ на каждом отрезке. Температура непрерывна при смене '
             'стадии, равенство производных в точке стыка отдельно не навязывается. '
             f'RMSE относительных времён по исключённым состояниям составила {fmt(100 * float(select_h["rms_elapsed_error_relative_width"]))}% '
             f'ширины фронта для выбранного закона и {fmt(100 * float(arrhenius["rms_elapsed_error_relative_width"]))}% для Аррениуса. '
             '[Сравнение законов скорости](heat_cv.csv) · [Коэффициенты обеих стадий](model.json)', '',
             '## Сравнение на тех же опытах', '',
             'Температура и состав сравниваются при одинаковом физическом времени в 49 точках от 3% до 97% '
             'эталонного температурного подъёма. Время воспламенения определяется по T₀+400 K, длительность фронта '
             'по интервалу 10–90%. В таблице приведены медианы абсолютных ошибок и 95-й процентиль MAE температуры.', '',
             '| Группа | Вариант | MAE T, K | P95, K | t₀.₀₃, % | Воспламенение, % | Длительность, % |',
             '|---|---|---:|---:|---:|---:|---:|']
    for group, caption in (('train','12 обучающих'), ('sobol','100 точек Соболя'), ('boundary','18 границ')):
        for name, label in LABELS.items():
            v = med(name, group, 'front_T_K_mae')
            p95 = ix[name, group, 'front_T_K_mae']['p95']
            clocks = [med(name, group, key) for key in ('t03_error_pct', 'ignition_error_pct', 'front_width_error_pct')]
            lines.append(f"| {caption} | {label} | {' | '.join(fmt(value) for value in (v, p95, *clocks))} |")
    lines += ['', 'Строка с эталонной отметкой — диагностика вклада ошибки индукции. В ней используется '
              'известное из CHEMAR время достижения отметки, а тепловой закон тот же, что в прогнозной строке. '
              'Замена только индукции оставляет длительность фронта прежней и увеличивает ошибку температуры. '
              'На границах при эталонной отметке значительно уменьшается верхний хвост ошибки, '
              'при этом сохраняется ошибка формы теплового фронта.', '',
              '| Медианные ошибки выбранной модели | Соболь | Границы |', '|---|---:|---:|']
    for field, label in (('front_H2_mae','H₂ на фронте, моль/м³'), ('front_O2_mae','O₂ на фронте, моль/м³'),
                         ('front_H2O_mae','H₂O на фронте, моль/м³'), ('front_pressure_Pa_mae','Давление на фронте, Па'),
                         ('terminal_T_K_error','Температура при 1 мс, K')):
        lines.append(f"| {label} | {fmt(med('split_selected','sobol',field))} | {fmt(med('split_selected','boundary',field))} |")
    lines += ['', '[Сводка температуры, давления и всех веществ](summary.csv) · [Ошибки по опытам](case_errors.csv)', '',
              '![Температура на контрольных фронтах](figures/temperature_fronts.png)', '',
              '![Концентрации на контрольной траектории](figures/concentrations.png)', '',
              '![Распределения ошибок](figures/errors.png)', '', '## Балансы и вычислительная стоимость', '']
    mass, atom, energy = [fmt(max(float(r[key]) for r in audit)) for key in ('mass_rel','elements_rel','energy_rel')]
    grid_temp = fmt(max(float(r['max_T_delta_K']) for r in grid))
    grid_time = fmt(max(float(r['max_timing_delta_ns']) for r in grid))
    lines += [f'На 118 состояниях максимальные невязки массы, элементов и энергии составили {mass}, {atom} и {energy}. '
              f'Двойная сетка теплового интеграла на {len(grid)} контрольных состояниях изменила температуру максимум '
              f'на {grid_temp} K и временные отметки максимум на {grid_time} нс. '
              'Начальный и равновесный составы прежние. Подтверждено достижение прежнего равновесия к 1 мс. '
              '[Балансы](conservation.csv) · [Сгущение сетки](grid_check.csv)', '',
              '| Модель | Общая фазовая подготовка, мс | Часы и выборка 2049 точек, мс | Полное время, мс |',
              '|---|---:|---:|---:|']
    for name in ('current', 'split_selected'):
        block = [r for r in time if r['model'] == name]
        phase = np.median([float(r['phase_s']) for r in block]) * 1000
        clocks = np.median([float(r['clock_and_sample_s']) + float(r['temperature_grid_setup_s']) for r in block]) * 1000
        total = np.median([float(r['total_s']) for r in block]) * 1000
        lines.append(f"| {LABELS[name]} | {' | '.join(fmt(v) for v in (phase, clocks, total))} |")
    lines += ['', 'Измерены расчёт часов и выборка температуры, давления и состава без записи на диск. '
              'Старое замыкание включает подготовку отдельной температурной сетки, новый тепловой закон '
              'обращается непосредственно через температуру. [Время по опытам](time_cost.csv)', '',
              '## Воспроизведение', '', '```powershell', 'python scripts/chemar_m21_two_stage_study.py',
              'python scripts/chemar_m21_two_stage_report.py', '```', '']
    (OUTPUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
