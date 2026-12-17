"""Publish compact CHEMAR data, learning curves and diagnostics."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import joblib

from chemar_independent_evaluate import FrozenSurrogate,error_window,interpolate,write_csv
from chemar_learning_data import DEFAULT_ROOT,read_curve
from chemar_learning_study import TargetTransform,compact_cases,prepare_test,ref_curve
from pilot_heat_release_fit import first_passage
from chemar_dataset.analysis import ignition_time,trajectory_path
from chemar_dataset.storage import read_json


METHODS=('polynomial','rbf','mlp')
LABELS={'polynomial':'Полином','rbf':'RBF','mlp':'MLP'}
COLORS=dict(polynomial='#176676',rbf='#b54835',mlp='#745da6')


def rows(path):
    with path.open(encoding='utf-8',newline='') as stream: return list(csv.DictReader(stream))


def number(value):
    return f'{float(value):.4g}'.replace('.',',')


def consolidate(root,plan):
    cases=[c for c in plan['cases'] if c['group']!='strict_diagnostics']
    data=compact_cases(root,cases)
    group=np.array([c['group'] for c in cases]); ids=np.array([c['experiment_id'] for c in cases]); flags=np.array([c['retain_full'] for c in cases]);
    names=('temperature_K','density_kg_m3','equivalence_ratio')
    initial=np.array([[c['parameters'][k] for k in names] for c in cases]); q=data[0]['q']
    common={name:np.stack([r[name] for r in data]) for name in data[0] if name!='q'}
    np.savez_compressed(root/'compact_dataset.npz',q=q,groups=group,experiment_ids=ids,initial=initial,
                        initial_columns=names,species=('H2','OH','H2O','O2','H2O2','HO2','H','O'),retain_full=flags,**common)
    meta=[]
    for case,record in zip(cases,data):
        info=read_json(root/'compact'/case['group']/f"{case['experiment_id']:04}.json")
        meta.append(dict(group=case['group'],experiment_id=case['experiment_id'],**case['parameters'],
                         equilibrium_T_K=float(record['t_uv_K']),induction_model_s=float(record['t_ind_model_s']),
                         early_temperature_marker_CHEMAR_s=float(np.interp(.03,record['q'],record['time_s'])),
                         ignition_CHEMAR_s=float(record['t_ignition_s']),relative_tolerance=info['solver']['relative_tolerance'],
                         absolute_tolerance=info['solver']['absolute_tolerance_mol_m3'],nonlinear_tolerance=info['solver']['nonlinear_tolerance'],
                         max_step_s=info['solver']['max_step_s'],native_rows=int(record['raw_rows']),
                         energy_error=float(record['relative_energy_max']),atom_error=float(record['relative_atom_max']),
                         eos_error=float(record['relative_eos_max']),retained_full=case['retain_full']))
    write_csv(root/'compact_metadata.csv',meta)
    return cases


def diagnostics(root,plan):
    compression=[]; strict=[]
    holdout=Path('output/dataset_chemar_independent_v1'); meta=read_json(holdout/'independent_design.json'); serial=set(meta['benchmark_ids'])
    for case in [c for c in plan['cases'] if c['retain_full']]:
        group=case['group']; id=case['experiment_id']; path=root/'full_diagnostics'/group/f'{id:04}.npz'
        with np.load(path) as x: raw=x['raw'][:,:11];columns=x['columns'][:11].tolist()
        if group=='strict_diagnostics':
            parent=holdout/('reference_serial' if id in serial else 'reference_parallel')
            references=[(1e-8,read_curve(trajectory_path(parent,case),columns,parquet=True))]
            nominal=root/'full_diagnostics'/'nominal_diagnostics'/f'{id:04}.npz'
            if nominal.is_file():
                with np.load(nominal) as data: references.append((1e-6,data['raw'][:,:11]))
            for rtol,old in references:
                T0=old[0,1];rise=old[:,1].max()-T0;front=first_passage(old,T0+np.array([.1,.9])*rise)
                error,maximum=error_window(raw,old,*front,1025)
                ignew=ignition_time(raw[:,0],raw[:,1]); igold=ignition_time(old[:,0],old[:,1])
                strict.append(dict(experiment_id=id,compared_rtol=rtol,strict_rtol=1e-9,
                                   ignition_difference_ns=(ignew-igold)*1e9,front_T_mae_K=float(np.mean(abs(error[:,0]))),
                                   front_T_max_K=float(maximum[0]),front_H2O_mae_pct=float(100*np.mean(abs(error[:,4]))/old[:,5].max()),
                                   final_T_difference_K=float(raw[-1,1]-old[-1,1])))
            continue
        c=compact_cases(root,[case])[0];compact=ref_curve(c);T0=raw[0,1];rise=raw[:,1].max()-T0;front=first_passage(raw,T0+np.array([.1,.9])*rise)
        error,maximum=error_window(compact,raw,*front,1025)
        compression.append(dict(group=group,experiment_id=id,native_rows=len(raw),compact_nodes=len(compact),
                                front_T_mae_K=float(np.mean(abs(error[:,0]))),front_T_max_K=float(maximum[0]),
                                front_H2O_mae_pct=float(100*np.mean(abs(error[:,4]))/raw[:,5].max()),
                                ignition_difference_ns=1e9*(ignition_time(compact[:,0],compact[:,1])-c['t_ignition_s'])))
    write_csv(root/'compression_check.csv',compression);write_csv(root/'strict_comparison.csv',strict)
    return compression,strict


def chemical_rate_check(root):
    model=FrozenSurrogate(); cases,geometry,reference=prepare_test(model)
    energies=[model.thermo.energies((r['targets'][1:]+r['targets'][:-1])/2)[0] for r in reference]
    def rates(cases_at_q,time_at_q,u):
        return -np.sum(np.diff(cases_at_q,axis=0)*u,axis=1)/np.diff(time_at_q)
    reference_rates=[rates(r['at_q'][:,3:],r['time_at'],u) for r,u in zip(reference,energies)]
    output=[]
    def append(predicted,label,n,design):
        for curve,r,u,base in zip(predicted,reference,energies,reference_rates):
            times=first_passage(curve,r['targets']); at_q=interpolate(curve,times)[:,3:]; estimate=rates(at_q,times,u)
            peak=base.max()
            output.append(dict(method=label,n_train=n,design=design,group=r['case']['group'],experiment_id=r['case']['experiment_id'],
                               reference_peak_W_m3=float(peak),model_peak_W_m3=float(estimate.max()),
                               peak_error_pct=float(100*(estimate.max()/peak-1)),
                               same_q_rate_mae_pct=float(100*np.mean(abs(estimate-base))/peak)))
    append([model.predict(c)[0] for c in cases],'frozen_baseline',80,'frozen')
    for path in sorted((root/'study').glob('*.joblib')):
        saved=joblib.load(path); transform=TargetTransform.__new__(TargetTransform)
        vars(transform).update(saved['transform_state']); settings=saved['config']
        append(geometry.predict(saved['fit'],transform),settings['method'],settings['n_train'],settings['design'])
    write_csv(root/'chemical_heat_release.csv',output)
    return output


def plots(root,matrix):
    fig,axes=plt.subplots(2,3,figsize=(11.8,7),layout='constrained')
    columns=[('front_T_mae_K_median','MAE T на фронте, K'),('front_H2O_mae_pct_median','MAE H₂O, % пика'),('ignition_pct_median','Ошибка задержки, %')]
    for group,row_axes in zip(('sobol','boundary'),axes):
        for ax,(metric,title) in zip(row_axes,columns):
            data=[r for r in matrix if r['group']==group]
            reference=next(r for r in data if r['method']=='frozen_baseline')
            ax.axhline(float(reference[metric]),color='#626c74',ls=':',label='Baseline')
            for method in METHODS:
                subset=[r for r in data if r['method']==method and r['design']=='interior']; subset.sort(key=lambda r:int(r['n_train']))
                ax.plot([int(r['n_train']) for r in subset],[float(r[metric]) for r in subset],color=COLORS[method],marker='o',label=LABELS[method])
                mixed=[r for r in data if r['method']==method and r['design']=='boundary_mix']
                ax.scatter([int(r['n_train']) for r in mixed],[float(r[metric]) for r in mixed],color=COLORS[method],s=48,marker='D')
            ax.set(xscale='log',yscale='log',xticks=[80,200,500,1000],xticklabels=[80,200,500,1000],title=title)
            ax.grid(alpha=.18)
        row_axes[0].set_ylabel('100 Соболя' if group=='sobol' else '18 граничных')
    axes[0,0].legend(frameon=False,fontsize=8);fig.supxlabel('Обучающих траекторий · ромбы обозначают замену 24 внутренних точек граничными')
    fig.savefig(root/'learning_curves.png',dpi=170);plt.close(fig)


def report(root,plan,matrix,strict,compression,chemical):
    lookup={(r['method'],int(r['n_train']),r['design'],r['group']):r for r in matrix}
    def fmt(row):
        metrics=('front_T_mae_K_median','front_H2O_mae_pct_median','ignition_pct_median','front_width_pct_median','phase_aligned_T_mae_K_median')
        return ' | '.join(number(row[m]) for m in metrics)
    paths=plan['cases']; count=Counter(c['group'] for c in paths); actual=root/'compact_dataset.npz'
    body=['# CHEMAR. Покрытие области и выбор метода аппроксимации','',
          'Сравнены полиномиальная регрессия, RBF и MLP при **80, 200, 500 и 1000** обучающих траекториях. '
          'Каждая следующая внутренняя выборка содержит предыдущую. При 200 и 1000 дополнительно выполнено сравнение при одинаковом N с заменой 24 внутренних точек граничными. '
          'Все модели используют общую физическую реконструкцию, прежнюю индукцию и рассчитанное равновесие. '
          'Сохранённый baseline с локальной коррекцией сравнивается отдельно. [План](plan.json) · [Кривые обучения](learning_curves.png)','',
          '## Данные и протокол','',
          f"Использованы 80 исходных обучающих и 10 исходных валидационных опытов. Добавлены {count['interior']} внутренних, {count['boundary_train']} граничных обучающих и {count['new_validation']} отдельных валидационных состояний. "
          'Наборы проверены на пересечения с архивом. Обучающая область совпадает с пилотом. В основной серии использованы численные настройки исходного пилота. '
          'Все конфигурации выбираются на 42 валидационных опытах. Оценка проводится на прежних 100 независимых точках Соболя и 18 независимых граничных точках. '
          'Тестовые траектории не участвуют в подборе гиперпараметров, обучении преобразования целей или локальной калибровке. Серия на 10 000 не запускалась.','',
          'Регрессоры получают одинаковые три признака и предсказывают логарифмы временных интервалов и один и тот же 16-компонентный PCA состава. '
          'PCA и нормировки строятся заново на каждой обучающей выборке. Критерий выбора — среднее нормированной ошибки температуры и нормированной ошибки H₂O на фронте. '
          'MLP в этой проверке — небольшая сеть с двумя скрытыми слоями и tanh. Сравнение описывает конкретные конфигурации. '
          '[Конфигурации и предупреждения оптимизаторов](study/selection.json)','',
          f'Компактный датасет занимает {number(actual.stat().st_size/1e6)} МБ. В каждой траектории сохранены {len(np.load(actual)["q"])} узла q, времена, температура, восемь концентраций и давление. '
          'В метаданных записаны начальные условия, температура равновесия, время индукции по сохранённой модели, время отметки q=0,03 и задержка CHEMAR, настройки и невязки. '
          f'Полные профили оставлены для {len(compression)} контрольных и {len(strict)} численных диагностик. '
          f'На контролях максимум MAE температуры при восстановлении фронта из компактных узлов — {number(max(r["front_T_mae_K"] for r in compression))} K, '
          f'максимум MAE H₂O — {number(max(r["front_H2O_mae_pct"] for r in compression))}% от пика. '
          '[Датасет](compact_dataset.npz) · [Метаданные](compact_metadata.csv) · [Проверка сжатия](compression_check.csv)','',
          '## Матрица 4 × 3 и граничная абляция','',
          'В таблицах указаны медианы по опытам. Ошибка ширины относится к интервалу q=0,10–0,90. '
          'Последний столбец использует диагностическое совмещение по медианному сдвигу температурных отметок. Основные ошибки используются при одинаковом физическом времени. '
          '[Все метрики](study/matrix.csv) · [Ошибки по опытам](study/per_experiment.csv)','']
    for group,title in (('sobol','100 состояний Соболя'),('boundary','18 граничных состояний')):
        body += [f'### {title}','', '| Данные | Метод | MAE T, K | MAE H₂O, % пика | Ошибка задержки, % | Ошибка ширины, % | MAE T после совмещения, K |',
                 '|---|---|---:|---:|---:|---:|---:|',f"| Пилот | Baseline | {fmt(lookup['frozen_baseline',80,'frozen',group])} |"]
        for n in (80,200,500,1000):
            for method in METHODS:
                body.append(f'| {n} | {LABELS[method]} | {fmt(lookup[method,n,"interior",group])} |')
        for n in (200,1000):
            for method in METHODS:
                body.append(f'| {n}, +24 граничные | {LABELS[method]} | {fmt(lookup[method,n,"boundary_mix",group])} |')
        body.append('')
    settings=read_json(root/'study'/'selection.json')
    networks=[s for s in settings if s.get('selected') and s['method']=='mlp']; warn_count=sum(v.get('convergence_warning',False) for v in networks)
    body += ['![Кривые обучения](learning_curves.png)','', '## Что показала проверка','',
             'Лимит оптимизации MLP после предварительной проверки увеличен с 650 до 5000 итераций. '
             'Для выбранных сетей, достигших этого лимита, выполнено дополнительное обучение из полученных весов с выбором по той же валидации. '
             f'У {warn_count} из {len(networks)} выбранных MLP сохранилось предупреждение о сходимости. '
             'Поэтому сравнение относится к проверенным настройкам обучения сети. [Первый прогон MLP](study_initial/selection.json) · [Продолжение оптимизации](study/mlp_optimisation_check.json)','']
    for n in (80,1000):
        best_degree=[min(s['validation_loss'] for s in settings if s['method']=='polynomial' and
                         s['n_train']==n and s['design']=='interior' and s['config']['degree']==degree) for degree in (3,5)]
        body += [f'При неизменной выборке N={n} увеличение степени полинома с 3 до 5 уменьшило валидационный критерий '
                 f'с {number(best_degree[0])} до {number(best_degree[1])}. Для каждой степени использован лучший по валидации штраф из проверенных.','']
    for group,title in (('sobol','Соболь'),('boundary','Границы')):
        at=lambda m,n,d='interior':lookup[m,n,d,group]
        best=min((at(m,1000) for m in METHODS),key=lambda x:float(x['front_T_mae_K_median']))
        p80,p1000=(at('polynomial',n)['front_T_mae_K_median'] for n in (80,1000))
        r80,r1000=(at('rbf',n)['front_T_mae_K_median'] for n in (80,1000))
        m1000=at('mlp',1000)['front_T_mae_K_median']
        body += [f"**{title}.** При росте выборки с 80 до 1000 медианная MAE T полинома меняется с {number(p80)} до {number(p1000)} K, "
                 f"у RBF — с {number(r80)} до {number(r1000)} K. При N=1000 MLP даёт {number(m1000)} K. "
                 f"Минимум по трём методам в этой строке матрицы у {LABELS[best['method']]}.",'']
    for n in (200,1000):
        snippets=[]
        for method in METHODS:
            a=lookup[method,n,'interior','boundary'];b=lookup[method,n,'boundary_mix','boundary']
            snippets.append(f"{LABELS[method]} {number(a['front_T_mae_K_median'])} → {number(b['front_T_mae_K_median'])} K")
        body+= [f"При N={n} замена 24 внутренних состояний граничными даёт на граничном тесте: "+', '.join(snippets)+'.','']
    for group,title in (('sobol','Соболь'),('boundary','Границы')):
        baseline=lookup['frozen_baseline',80,'frozen',group]
        body += [f"Для замороженного baseline на наборе «{title}» диагностическое совмещение уменьшило медианную MAE T с "
                 f"{number(baseline['front_T_mae_K_median'])} до {number(baseline['phase_aligned_T_mae_K_median'])} K. "
                 f"Медианная ошибка H₂O при одинаковом q — {number(baseline['same_q_H2O_mae_pct_median'])}% от пика.",'']
        best=min((r for r in matrix if r['group']==group and int(r['n_train'])==1000),key=lambda x:float(x['front_T_mae_K_median']))
        power=[r for r in chemical if r['group']==group and r['method']==best['method'] and r['n_train']==1000 and r['design']==best['design']]
        power_error=np.median([abs(r['peak_error_pct']) for r in power])
        body += [f"Для лучшей по температуре версии N=1000 на наборе «{title}» медианная MAE T при диагностическом совмещении падает с "
                 f"{number(best['front_T_mae_K_median'])} до {number(best['phase_aligned_T_mae_K_median'])} K. "
                 f"Ошибка H₂O при одинаковом q составляет {number(best['same_q_H2O_mae_pct_median'])}% от пика, "
                 f"ошибки ширины и максимальной интервальной скорости нагрева — {number(best['front_width_pct_median'])}% и {number(best['peak_bin_heating_rate_pct_median'])}% соответственно. "
                 f"Медианная ошибка максимального объёмного тепловыделения — {number(power_error)}%.",'']
    body += ['Химическая мощность на интервалах одинакового q вычислена как $-\sum_i u_i(T_{\mathrm{mid}})\Delta c_i/\Delta t$. '
             'Это конечная разность баланса внутренней энергии при постоянном объёме. [Пиковые мощности и профиль по q](chemical_heat_release.csv)','']
    body+=['## Численная погрешность CHEMAR','',
           'Для двух худших внутренних и двух худших граничных опытов исходной проверки выполнено уточнение rtol от 1e-8 до 1e-9. '
           'Для тех же начальных состояний дополнительно выполнен расчёт с rtol=1e-6, как в обучающей выборке. '
           'Сравнение сделано в то же физическое время. Диагностика не входит в обучение.', '',
           '| Опыт | Сравниваемый rtol | Сдвиг задержки, нс | MAE T на фронте, K | Макс. ошибка T на фронте, K |',
           '|---:|---:|---:|---:|---:|']
    for r in strict: body.append(f"| {r['experiment_id']} | {number(r['compared_rtol'])} | {number(r['ignition_difference_ns'])} | {number(r['front_T_mae_K'])} | {number(r['front_T_max_K'])} |")
    a=[r for r in strict if r['compared_rtol']==1e-8]; b=[r for r in strict if r['compared_rtol']==1e-6]
    body+=['',f'Уточнение эталона с 1e-8 до 1e-9 меняет максимальную температуру на фронте в сравниваемый момент не более чем на {number(max(r["front_T_max_K"] for r in a))} K. '
           f'Траектории с обучающим допуском 1e-6 расходятся со строгими на {number(min(r["front_T_mae_K"] for r in b))}–{number(max(r["front_T_mae_K"] for r in b))} K по MAE на этих четырёх фронтах. '
           'Разница допусков уже существенна для интерпретации ошибок лучших аппроксиматоров. Четыре повтора характеризуют эти опыты. '
           '[Повторные расчёты](strict_comparison.csv) · [Полная таблица](study/matrix.csv)','',
           '## Воспроизведение','', '~~~powershell','python scripts/chemar_learning_data.py',
           'python scripts/chemar_learning_data.py --phase nominal --workers 4',
           'python scripts/chemar_learning_study.py --mlp-max-iter 650 --study-folder study_initial','python scripts/chemar_learning_study.py',
           'python scripts/chemar_learning_study.py --continue-mlp','python scripts/chemar_learning_report.py','~~~','']
    (root/'REPORT.md').write_text('\n'.join(body),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=DEFAULT_ROOT);args=parser.parse_args()
    root=args.root;plan=read_json(root/'plan.json');matrix=rows(root/'study/matrix.csv')
    consolidate(root,plan);compression,strict=diagnostics(root,plan);plots(root,matrix)
    chemical=chemical_rate_check(root);report(root,plan,matrix,strict,compression,chemical)


if __name__=='__main__':
    main()
