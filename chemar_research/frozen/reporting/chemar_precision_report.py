"""Summarize the three CHEMAR precision, phase and timing experiments."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chemar_precision_data import ROOT


LEVELS=('D1','D2','D3','D4')
GROUPS=('sobol','boundary')
GROUP_LABELS={'sobol':'Соболь','boundary':'Границы'}
LABELS=dict(polynomial='Полином',rbf='RBF',gp='Гауссовский процесс',mlp='MLP',baseline='Baseline')
COLORS=dict(polynomial='#176676',rbf='#b54835',gp='#467b3f',mlp='#745da6',baseline='#68707a')


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def document(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value):
    return f'{float(value):.4g}'.replace('.',',')


def plots(root,full,phase,timing):
    figure,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,group in zip(axes,GROUPS):
        for method in ('polynomial','rbf','mlp'):
            order={r['dataset']:r for r in full if r['method']==method and r['group']==group}
            ax.plot(LEVELS,[float(order[d]['front_T_mae_K_median']) for d in LEVELS],marker='o',color=COLORS[method],label=LABELS[method])
        ax.set(title=GROUP_LABELS[group],xlabel='Датасет обучения',ylabel='Медиана MAE T на фронте, K')
        ax.grid(alpha=.16)
    axes[0].legend(frameon=False,fontsize=9)
    figure.savefig(root/'precision_curves.png',dpi=170);plt.close(figure)

    figure,axes=plt.subplots(1,2,figsize=(9.5,4),layout='constrained')
    methods=('polynomial','rbf','gp','mlp'); index=np.arange(len(methods))
    for ax,group in zip(axes,GROUPS):
        lookup={(r['dataset'],r['method']):r for r in phase if r['group']==group}
        for offset,label,color in ((-.18,'D1','#ad5439'),(.18,'D4','#176676')):
            ax.bar(index+offset,[float(lookup[label,m]['rmse']) for m in methods],.34,label=label,color=color)
        ax.axhline(float(lookup['frozen','baseline']['rmse']),color='#68707a',ls=':',label='Baseline')
        ax.set(yscale='log',title=GROUP_LABELS[group],ylabel='RMSE t₀.₀₃, нс',xticks=index,
               xticklabels=['Полином','RBF','GP','MLP'])
        ax.grid(axis='y',alpha=.16)
    axes[0].legend(frameon=False,fontsize=9)
    figure.savefig(root/'phase_comparison.png',dpi=170);plt.close(figure)

    figure,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    labels=list(dict.fromkeys(r['model'] for r in timing))
    names=['Baseline','С новым t₀.₀₃']
    indices=np.arange(len(labels))
    detailed=np.median([float(r['detailed_total_s']) for r in timing if r['model']=='frozen_baseline'])
    axes[0].bar(np.arange(3),[detailed]+[np.median([float(r['total_s']) for r in timing if r['model']==m]) for m in labels],
                color=['#b54835','#176676','#467b3f'])
    axes[0].set(xticks=np.arange(3),xticklabels=['CHEMAR',*names],yscale='log',ylabel='Время с общей выгрузкой, с')
    cumulative=np.zeros(len(labels))
    for field,label,color in (('equilibrium_and_state_s','Равновесие и состояния','#176676'),
                              ('physical_projection_s','Проекция состава','#b54835'),
                              ('clock_and_interpolation_s','Часы и интерполяция','#a87029'),
                              ('phase_regression_s','Фазовая регрессия','#745da6'),
                              ('shared_csv_and_grid_s','Общая выгрузка','#8693a1')):
        value=1e3*np.array([np.median([float(r[field]) for r in timing if r['model']==m]) for m in labels]);
        axes[1].bar(indices,value,bottom=cumulative,label=label,color=color);cumulative+=value
    axes[1].set(xticks=indices,xticklabels=names,ylabel='Медианное время этапа, мс')
    axes[1].legend(frameon=False,fontsize=8)
    figure.savefig(root/'acceleration.png',dpi=170);plt.close(figure)


def create_report(root,full,phase,timing,plan,transfer,cadence,changes):
    outcome=document(root/'analysis_done.json'); champion=outcome['phase_champion']
    full_index={(r['dataset'],r['method'],r['group']):r for r in full}
    chosen={r['method']:r for r in document(root/'phase_model_selection.json') if r.get('selected')}
    body=['# CHEMAR. Точность обучающих данных, фаза фронта и ускорение','',
          '## 1. Парный эксперимент по допускам','',
          'Использованы одни и те же 200 состояний из прежнего набора с граничными точками. '
          'Это 80 исходных, 96 внутренних и 24 граничных обучающих состояния. '
          'Общий независимый эталон включает прежние 100 состояний Соболя и 18 граничных точек при rtol=1e-9. '
          'У наивысшего обучающего уровня и эталона один допуск. Эталон остаётся численным приближением. '
          'Детальный механизм и исходный baseline не переобучались. Серия на 10 000 не запускалась. [План](plan.json)','',
          '| Датасет | Число траекторий | rtol | atol, моль/м³ | Шаг записи состояния |','|---|---:|---:|---:|---:|']
    for d in LEVELS:
        item=plan['levels'][d];s=item['settings'];body.append(f"| {d} | 200 | {s['relative_tolerance']:.0e} | {s['absolute_tolerance_mol_m3']:.0e} | {item['save_every']} |")
    body += ['', 'Нормированный допуск Ньютона 1e-3, максимальный шаг 1e-6 с и горизонт 1 мс одинаковы. '
             'Прореживание влияет только на запись, и отдельно сопоставлено с записью каждого принятого шага. '
             'На каждом уровне обучены одинаковые конфигурации полинома, RBF и MLP. '
             'Общее преобразование целей, включая 16-компонентный PCA состава, построено один раз по D4 без использования тестовых траекторий. '
             '[Конфигурации](full_model_training.json) · [Контроль записи](cadence_validation.csv)','',
             'Медианы по опытам ниже относятся к физическому времени на фронте q=10–90%. '
             'Первая цифра в ячейке — 100 состояний Соболя, вторая — 18 граничных состояний.','',
             '| Датасет | Полином, MAE T, K | RBF, MAE T, K | MLP, MAE T, K |','|---|---:|---:|---:|']
    for name in LEVELS:
        cells=[' / '.join(fmt(full_index[name,method,g]['front_T_mae_K_median']) for g in GROUPS) for method in ('polynomial','rbf','mlp')]
        body.append('| '+' | '.join([name,*cells])+' |')
    body+=['','[Таблица температуры, H₂O и задержки](dataset_model_table.csv) · [Ошибки по опытам](dataset_model_cases.csv) · '
           '[Парное изменение D4 − D1](paired_model_improvements.csv) · [D1](datasets/D1.npz) · [D2](datasets/D2.npz) · [D3](datasets/D3.npz) · [D4](datasets/D4.npz)','',
           '| Обучающие данные | Медиана сдвига t₀.₀₃ к D4, нс | RMSE, нс |','|---|---:|---:|']
    for r in changes: body.append(f"| {r['dataset']} | {fmt(r['signed_median'])} | {fmt(r['rmse'])} |")
    max_stride=max(abs(float(r['t03_difference_ns'])) for r in cadence)
    body += ['',f'В контрольных опытах максимальная разность t₀.₀₃ между прореженной и полной записью составила {fmt(max_stride)} нс. '
             '[Различия концентраций исходных данных при одинаковом q](paired_input_composition_differences.csv)', '',
             '![Влияние точности обучающих данных](precision_curves.png)','','## 2. Отдельная аппроксимация фазы','',
             'Мишень — абсолютное время первого достижения температуры T₀+0,03(Tᵤᵥ−T₀). '
             'Каждый метод аппроксимирует логарифм времени в секундах. Конфигурации выбраны по RMSE в наносекундах на четырёх блоках '
             'перекрёстной проверки внутри D4, со стратификацией по наличию граничных точек. '
             'Та же конфигурация заново обучена на D1 для проверки чувствительности к точности исходных данных. '
             'Независимая выборка в выборе конфигураций не участвовала. [Гауссовский процесс](https://scikit-learn.org/stable/modules/gaussian_process.html) · [Конфигурации](phase_model_selection.json)','',
             '| Метод | CV RMSE, нс | D1, Соболь / границы, нс | D4, Соболь / границы, нс |','|---|---:|---:|---:|']
    indexed={(r['dataset'],r['method'],r['group']):r for r in phase}
    for method in ('polynomial','rbf','gp','mlp'):
        vals=[' / '.join(fmt(indexed[d,method,g]['rmse']) for g in GROUPS) for d in ('D1','D4')]
        body.append(f"| {LABELS[method]} | {fmt(chosen[method]['cv_rmse_ns'])} | "+' | '.join(vals)+' |')
    frozen=' / '.join(fmt(indexed['frozen','baseline',g]['rmse']) for g in GROUPS)
    body+=['',f'Для замороженного baseline RMSE t₀.₀₃ равна {frozen} нс. Выбранный по CV фазовый метод — **{LABELS[champion]}**. '
           'При проверке переноса он меняет только время первой тепловой отметки и сдвигает последующие тепловые узлы на ту же величину. '
           'Проверка переноса выполнена отдельно от фиксированного baseline. [Ошибки фазовых моделей](phase_table.csv) · [Ошибки по опытам](phase_cases.csv)','',
           '| Группа | Медиана MAE T на фронте у baseline, K | После подстановки нового t₀.₀₃, K |','|---|---:|---:|']
    for group in GROUPS:
        ix={r['method']:r for r in transfer if r['group']==group}
        body.append(f"| {GROUP_LABELS[group]} | {fmt(ix['frozen_baseline']['front_T_mae_K_median'])} | {fmt(ix[f'{champion}_phase_only']['front_T_mae_K_median'])} |")
    body+=['','| Группа | Медиана нормированной MAE H₂O у baseline, % | После подстановки, % | Максимальная ошибка конечной T после подстановки, K |',
           '|---|---:|---:|---:|']
    for group in GROUPS:
        baseline, corrected = (next(row for row in transfer if row['group'] == group and row['method'] == method)
                               for method in ('frozen_baseline', f'{champion}_phase_only'))
        body.append('| ' + ' | '.join([GROUP_LABELS[group], fmt(baseline['front_H2O_mae_pct_median']),
                                     fmt(corrected['front_H2O_mae_pct_median']), fmt(corrected['final_T_error_K_max'])]) + ' |')
    body+=['','[Фронт и конечное состояние после замены первого времени](phase_transfer.csv)','','![Сравнение фазовых регрессий](phase_comparison.png)','','## 3. Ускорение','',
           'На шести заранее выбранных одинаковых начальных состояниях CHEMAR запускался последовательно при rtol=1e-9, с записью каждого принятого шага. '
           'Обе модели приводятся к одному CSV с 2049 моментами, температурой, давлением и восемью концентрациями. '
           'Во время суррогата включены расчёт UV-равновесия и подготовка состояний, проекция состава на балансы H/O и энергии в узлах, построение временной сетки, интерполяция и запись общего CSV. '
           'В строке с новой фазой учтён вызов фазовой регрессии. Коэффициенты и библиотеки загружаются один раз. '
           'Время CHEMAR включает запуск, штатную запись и преобразование его CSV к общему выходу. Для суррогата используется медиана пяти повторов на каждый случай. '
           'Ускорение — медиана парных отношений времени CHEMAR к времени суррогата. [Парные замеры и этапы](timing.csv)','',
           '| Вариант | Медиана CHEMAR, с | Медиана суррогата, с | Медианное ускорение | Диапазон по шести опытам |','|---|---:|---:|---:|---:|']
    for label,name in [('frozen_baseline','Baseline'),(f'{champion}_phase_only','Новая фаза')]:
        rs=[x for x in timing if x['model']==label]
        speedups = [float(row['speedup']) for row in rs]
        medians = [fmt(np.median([float(row[field]) for row in rs]))
                   for field in ('detailed_total_s', 'total_s', 'speedup')]
        body.append(f"| {name} | {' | '.join(medians)}× | {fmt(min(speedups))}–{fmt(max(speedups))}× |")
    body+=['','![Измеренное ускорение и этапы вычисления](acceleration.png)','','## Воспроизведение','',
           '~~~powershell','python scripts/chemar_precision_data.py','python scripts/chemar_precision_study.py',
           'python scripts/chemar_precision_report.py','~~~','']
    (root/'REPORT.md').write_text('\n'.join(body),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();r=a.root
    full=rows(r/'dataset_model_table.csv');phase=rows(r/'phase_table.csv');timing=rows(r/'timing.csv');plan=document(r/'plan.json')
    plots(r,full,phase,timing)
    create_report(r,full,phase,timing,plan,rows(r/'phase_transfer.csv'),rows(r/'cadence_validation.csv'),rows(r/'paired_input_phase_differences.csv'))


if __name__=='__main__':
    main()
