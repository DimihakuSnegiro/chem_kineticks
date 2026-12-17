"""Build and execute the single CHEMAR research notebook."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat as nbf
from nbclient import NotebookClient


NOTEBOOK = Path('notebooks/CHEMAR.ipynb')
AUDIT_NOTEBOOK = Path('notebooks/CHEMAR_AUDIT.ipynb')


def execute_notebook(nb, path):
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='chemar-notebook-') as temp:
        os.environ['JUPYTER_RUNTIME_DIR'] = temp
        environment = dict(os.environ, IPYTHONDIR=temp)
        NotebookClient(nb, kernel_name='python3', timeout=120, resources={'metadata':{'path':str(Path.cwd())}}).execute(
            env=environment)
    nbf.validate(nb)
    nbf.write(nb, path)
    print(f'Saved executed notebook to {path}', flush=True)


def main():
    nb = nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3', 'language':'python', 'name':'python3'}})
    md = lambda text:nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))
    code = lambda text:nb.cells.append(nbf.v4.new_code_cell(text.strip()))
    md(r"""
# CHEMAR. От детальной кинетики к ML-идентификации

Результаты собраны по этапам от проверки решателя и выбора суррогата до фазовой геометрии M2.1 и предсказания её кинетических параметров. Возле ноутбука лежит единый архив `chemar_results.sqlite` с данными, таблицами, графиками и обученным ML-предиктором.

**Основной результат.** Надёжная фазовая геометрия и точные часы проверяются независимо. Завершённый ML-эксперимент предсказывает время индукции, форму её кривой и коэффициенты положительной скорости тепловыделения по начальному состоянию. Тройка $A,n,E_a$ рассматривается ниже в отдельном эксперименте по идентифицируемости.
""")
    code(r"""
from io import BytesIO
from pathlib import Path
import json, sqlite3, zlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

location = Path.cwd()
db = next((p for p in (location / 'chemar_results.sqlite', location / 'notebooks/chemar_results.sqlite') if p.is_file()), None)
if db is None:
    raise FileNotFoundError('Откройте ноутбук из папки проекта или notebooks рядом с chemar_results.sqlite')
conn = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)
pd.set_option('display.precision', 4)
plt.rcParams.update({'figure.dpi': 115, 'axes.spines.top': False, 'axes.spines.right': False})

def query(sql, params=()):
    return pd.read_sql_query(sql, conn, params=params)

def document(name):
    return json.loads(conn.execute('SELECT json FROM documents WHERE name=?', (name,)).fetchone()[0])

def asset(name):
    return conn.execute('SELECT data FROM assets WHERE name=?', (name,)).fetchone()[0]

def trajectory(dataset, experiment_id):
    row = conn.execute('SELECT data FROM trajectories WHERE dataset=? AND experiment_id=?', (dataset, experiment_id)).fetchone()
    if row is None:
        raise KeyError((dataset, experiment_id))
    curve = np.load(BytesIO(zlib.decompress(row[0])), allow_pickle=False)
    return pd.DataFrame(curve, columns=document('trajectory_columns'))
""")
    md(r"""
## 1. Каталог и разбиение

D1–D4 содержат одни и те же 200 начальных состояний, пересчитанных при разных допусках. Двенадцать состояний M2.1 — подмножество D4. Подробные проверочные состояния состоят из 100 точек Соболя и 18 граничных точек. Ранние исследования использовали их для сравнения и выбора структуры, в новой ML-подгонке и выборе регрессий используются только D4.
""")
    code(r"""
display(query('SELECT dataset AS Набор, trajectories AS Траекторий, rtol, "group" AS Назначение FROM datasets'))
print('12 опорных состояний:', ', '.join(map(str, document('m21_selection')['training_ids'])))
sample = trajectory('D4', 105)
display(sample.loc[:, ['time_s', 'temperature_K', 'pressure_Pa', 'H2O']].iloc[[0, 8, 90, -1]])
""")
    md(r"""
## 2. Сходимость, объём обучения и фазовый суррогат

В исходном пилоте одностадийная и двухстадийная схемы, диссоциация, табличное тепловыделение и локальная коррекция сравнивались на одних и тех же десяти опытах. В дальнейшем ужесточение допуска решателя уменьшило ошибку полинома и RBF. Размер выборки, покрытие области и метод аппроксимации проверялись отдельно. Перенос гауссовского прогноза $t_{0.03}$ на прежнюю форму фронта сократил типичную температурную ошибку. Плотная сетка временных отметок дополнительно улучшила медиану.
""")
    code(r"""
pilot = query('''SELECT model_id AS Модель, ignition_median_abs_pct AS Воспламенение_pct,
                        front_T_mae_median_K AS Фронт_K, front_H2O_mae_median_pct_of_peak AS H2O_pct,
                        terminal_T_median_abs_K AS Конец_K FROM pilot_comparison''')
display(pilot)
display(query('''SELECT model_id AS Модель, front_same_time_mae_K AS Фронт_K, final_T_error_K AS Конец_K
                 FROM pilot_cases WHERE experiment_id=51 AND model_id IN ('tabulated_heat_release','local_clock_correction')'''))
""")
    code(r"""
d4 = query('''SELECT dataset AS Набор, method AS Метод, "group" AS Группа,
              front_T_mae_K_median AS MAE_K FROM precision_models''')
display(d4.pivot(index=['Набор', 'Группа'], columns='Метод', values='MAE_K').round(3))
learning = query('''SELECT n_train AS Траекторий, method AS Метод, front_T_mae_K_median AS MAE_K
                    FROM learning_matrix WHERE design='interior' AND "group"='sobol' ''')
display(learning.pivot(index='Траекторий', columns='Метод', values='MAE_K').round(3))
""")
    code(r"""
gp = query('''SELECT "group" AS Группа, rmse AS RMSE_нс FROM precision_phase WHERE dataset='D4' AND method='gp' ''')
display(gp)
phase = query('''SELECT method AS Модель, "group" AS Группа, front_T_mae_K_median AS Медиана_MAE_K,
                        front_T_mae_K_p95 AS P95_K FROM dense_phase
                 WHERE method IN ('frozen_gp','clock_best','clock_frozen_phase')''')
display(phase.round(4))
timing = query('SELECT model, detailed_total_s, total_s, speedup FROM precision_timing')
display(timing.groupby('model', sort=False).median().rename(columns={
    'detailed_total_s':'CHEMAR, с', 'total_s':'Суррогат, с', 'speedup':'Ускорение, ×'}).round(4))
""")
    md(r"""
## 3. M0, M1 и термодинамическое равновесие

M0 — необратимая глобальная реакция. M1 — та же реакция с обратимостью и прежними коэффициентами прямой ветви. Для 20 необратимых расчётов конечная температура вышла за пределы термоданных. Парное сравнение использует 98 допустимых состояний. Отдельный факторный UV-эксперимент менял набор веществ при той же внутренней энергии и объёме.
""")
    code(r"""
eq = query('''SELECT model AS Модель, n AS Опыты, mae AS MAE_K, max_ae AS Макс_K FROM reversible_summary
              WHERE cohort='all' AND quantity='T_K' AND model IN
                  ('terminal_irrev','terminal_rev_paired','terminal_rev','full_uv')''')
display(eq.round(3))
radical = query('''SELECT subset AS Состав, T_mae_K AS MAE_K FROM radical_summary WHERE cohort='all' ''')
contrib = query('''SELECT radical AS Радикал, alone_mean_K AS Первый_K, add_last_mean_K AS Последний_K,
                         shapley_mean_K AS Средний_вклад_K FROM radical_contributions''')
display(radical.round(4), contrib.round(2))
fig, ax = plt.subplots(figsize=(7, 3.2), layout='constrained')
show = radical[radical['Состав'] != 'full8']
ax.bar(show['Состав'], show.MAE_K, color='#287b83'); ax.set(yscale='log', ylabel='MAE T равновесия, K')
ax.tick_params(axis='x', rotation=35); plt.show()
""")
    md(r"""
## 4. Структурная проверка M2 и M2.1

У линейной M2 малая ошибка конечной температуры сочеталась с ошибками основных компонентов около 20–25% при одинаковой T. M2.1 использует кусочно-линейный состав, постоянную внутреннюю энергию и физически согласованную проекцию промежуточного состава. Один узел на 46% подъёма T — минимальная диагностическая конфигурация, прошедшая порог 5%.

Диагностические варианты 1, 2 и 4 узлов строились с известными траекториями. Строки проверочных состояний показывают прогноз из начальных условий, без построения узлов по их траекториям. Метрика рассчитана на 513 общих температурных точках.
""")
    code(r"""
phase = query('''SELECT scope AS Группа, model AS Модель, quantity AS Компонент, median AS NMAE_pct
                 FROM m2_m21_phase WHERE scope IN ('train','sobol','boundary') AND metric='nmae_pct'
                 AND quantity IN ('H2','O2','H2O','H','O','OH')''')
display(phase.pivot(index=['Группа','Модель'], columns='Компонент', values='NMAE_pct').round(3))
peak = query('''SELECT species, reference_interior, prediction_interior, amplitude_error_pct
                FROM m21_peaks WHERE split='test' AND model='M2.1_prediction' ''')
peak['abs_amplitude'] = peak.amplitude_error_pct.abs()
display(peak.groupby('species')[['reference_interior','prediction_interior','abs_amplitude']].agg(
    {'reference_interior':'sum','prediction_interior':'sum','abs_amplitude':'median'}).round(3))
display(Image(data=asset('phase_geometry'), width=940))
""")
    md(r"""
## 5. Обратная задача Аррениуса

Основные коэффициенты подбирались взвешенным МНК по температуре, главным концентрациям и двум временным отметкам. Оптимизация использовала $\ln k_{1100}, n/10, E_a/(10^4R)$. Синтетическая проверка M2.1 отделяет ошибку численного решения от ограничения замыкания на CHEMAR. Большой разброс отдельных коэффициентов и граница $E_a$ у совместной подгонки ограничивают интерпретацию трёх параметров.
""")
    code(r"""
old = document('m0_coefficients')['joint']
new = document('inverse_coefficients')
display(pd.DataFrame.from_dict({'M0 по CHEMAR':old, 'M2.1 по CHEMAR':new['joint'],
    'M2.1 по суррогату':new['joint_surrogate'], 'M2.1, половинный вес времён':new['half_time_weight']}, orient='index'))
synthetic = document('inverse_synthetic')
display(pd.DataFrame.from_dict({key:synthetic[key] for key in ('expected', 'recovered')}, orient='index'))
print(f"Максимальная относительная ошибка k(T) на синтетике: {synthetic['checks']['max_k_relative_error']:.3g}")
svd = query('''SELECT fit, loss, condition, singular_max, singular_mid, singular_min, active_Ea
               FROM inverse_svd WHERE fit IN ('joint','joint_surrogate','individual_105')''')
display(svd.round(4))
display(Image(data=asset('inverse_rates'), width=900))
""")
    md(r"""
## 6. Раздельная индукция и скорость тепловыделения

На 12 траекториях сначала выбрали параметрический прогноз времени $t_{0.03}$, затем закон скорости для $z=-\ln(1-s)$, где $s$ — относительный подъём температуры на неизменной фазовой кривой. Смена только индукционной отметки с прежней скоростью не улучшила фронт. Раздельная подгонка формы скорости снизила типичную ошибку, особенно на внутренних состояниях.
""")
    code(r"""
metrics = ['front_T_K_mae', 't03_error_pct', 'ignition_error_pct', 'front_width_error_pct', 'terminal_T_K_error']
labels = ['MAE фронта, K', 'Начало, %', 'Воспламенение, %', 'Ширина, %', 'T при 1 мс, K']
stages = query('SELECT * FROM two_stage_cases')
stage_median = stages.groupby(['cohort','model'], sort=False)[metrics].agg(lambda v: v.abs().median())
display(stage_median.loc[[('train','current'),('train','split_selected'),('sobol','current'),('sobol','split_selected'),
                          ('boundary','current'),('boundary','split_selected')]].set_axis(labels, axis=1).round(3))
display(Image(data=asset('two_stage_fronts'), width=900))
""")
    md(r"""
## 7. ML-идентификация параметров часов M2.1

Из каждой сохранённой траектории D4 извлечены $\ln \tau$ и $\ln \eta$ индукции, а также коэффициенты закона $\log(dz/dt)$. Здесь $\tau$ — время достижения 3% подъёма температуры, $\eta$ — показатель степенной кривой до этой отметки. После неё положительная скорость восстанавливается экспонентой прогнозируемой функции. Сравнены полиномиальная регрессия и RBF. На четырёх обучающих блоках внутренние и граничные состояния учитывались с равным весом. Фазовые узлы и равновесие сохранены.

В сравнении присутствует контроль, обученный на **тех же 200** траекториях. Это прежняя общая формула индукции и тепловыделения, переоценённая на D4. Он позволяет отличить выигрыш от расширения обучающей выборки по сравнению с прежними 12 опытами от выигрыша другой кинетической параметризации.
""")
    code(r"""
meta = document('ml_protocol')
print('Обучение:', meta['learn_states'], '| Проверка:', meta['holdout_states'], '| Тепловой базис:', meta['heat_basis'])
trial = query('''SELECT head, algorithm, basis, epsilon, alpha, interior_rmse_width, boundary_rmse_width, rmse_ns
                 FROM ml_cv WHERE selected=1''')
display(trial)
ml = query('SELECT * FROM ml_case_errors')
display(query('SELECT * FROM ml_training_targets WHERE experiment_id=105').round(6))
oof = query('SELECT * FROM ml_cv_induction_cases')
fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
ax.scatter(1e6*oof.t_ref_s, 1e9*(oof.t_oof_s-oof.t_ref_s), s=14, alpha=.7, color='#277b83')
ax.axhline(0, color='.45', lw=.8); ax.set(xlabel='Эталонное время t₀.₀₃, мкс', ylabel='Ошибка CV, нс'); plt.show()
""")
    code(r"""
description = {'current':'Аррениус · 12', 'split_selected':'Две стадии · 12', 'shared_D4':'Общий закон · 200', 'ML_D4':'ML · 200'}
comparison = pd.concat([stages.loc[stages.cohort.ne('train') & stages.model.isin(['current','split_selected']),
                                 ['cohort','model','experiment_id',*metrics]], ml[['cohort','model','experiment_id',*metrics]]])
comparison['Метод'] = comparison.model.map(description)
medians = comparison.groupby(['cohort','Метод'], sort=False)[metrics].agg(lambda v: v.abs().median())
medians.columns = labels
display(medians.round(4))
display(comparison.groupby(['cohort','Метод'], sort=False)['front_T_K_mae'].agg(
    median='median', P95=lambda v: v.quantile(.95), maximum='max').round(3))
chosen = ml[ml.model == 'ML_D4']
same = ml[ml.model == 'shared_D4']
gain = same.groupby('cohort').front_T_K_mae.median() / chosen.groupby('cohort').front_T_K_mae.median()
print(f"Уменьшение медианной MAE против общего закона при одинаковом числе траекторий: {gain['sobol']:.1f}× на Соболе, {gain['boundary']:.1f}× на границах.")
""")
    code(r"""
ex = query('SELECT * FROM ml_example_curves')
fig, axes = plt.subplots(1, ex.experiment_id.nunique(), figsize=(12, 3.4), layout='constrained', sharey=True)
for ax, (case, panel) in zip(axes, ex.groupby('experiment_id', sort=False)):
    for key, name, color in [('CHEMAR_K','CHEMAR','#273d49'),('shared_D4_K','Общий закон · 200','#ad563d'),('ML_K','ML · 200','#278080')]:
        ax.plot(panel.time_us, panel[key], label=name, color=color, lw=1.45, ls='--' if key=='ML_K' else '-')
    ax.set(title=f'Опыт {case}', xlabel='Время, мкс'); ax.grid(alpha=.16)
axes[0].set_ylabel('Температура, K'); axes[0].legend(frameon=False, fontsize=8); plt.show()
audit = query('SELECT mass_rel, elements_rel, energy_rel, min_C FROM ml_conservation')
cost = query('SELECT phase_s,inference_s,evaluation_s,total_s FROM ml_timing')
print('Максимальные невязки массы, элементов и энергии:', ', '.join(f'{x:.3g}' for x in audit.iloc[:, :3].max()))
print(f"Медианное полное время ML-расчёта на 2049 точках: {1000*cost.total_s.median():.2f} мс")
""")
    md(r"""
## 8. Что воспроизводится и где лежит

Критические проверки вынесены в [ноутбук аудита](CHEMAR_AUDIT.ipynb). [Подробное руководство по исследованию](../docs/CHEMAR_RESEARCH_GUIDE.md) описывает протоколы, решения, ограничения и расположение файлов.

""")
    code(r"""
display(query('''SELECT cohort AS Группа, cases AS Опыты, min_D4 AS Мин_расстояние_до_D4,
                        outside_hull AS Вне_оболочки_D4 FROM audit_split_summary'''))
display(query('''SELECT mode AS Способ, SUM(cases) AS Опыты, MAX(energy_rel) AS Макс_невязка_энергии,
                        SUM(balances_passed) AS Балансы_прошли FROM audit_thermo_summary
                 WHERE cohort!='synthetic' GROUP BY mode'''))
if conn.execute("SELECT 1 FROM sqlite_master WHERE name='blind_extended_metrics'").fetchone():
    print('Самостоятельная проверка замороженной ML‑M2.1 на новых состояниях')
    display(query('''SELECT "group" AS Группа, n AS Опыты, median AS Медиана_MAE_K, p95 AS P95_K, p99 AS P99_K,
                           maximum AS Максимум_K FROM blind_extended_metrics
                    WHERE scope='per_case_MAE' AND channel='temperature_K' AND "group" IN ('sobol','boundary')''').round(3))
""")
    md(r"""
Координаты 118 проверочных состояний отделены от D4. Эти состояния ранее участвовали в выборе структуры, поэтому проверка независима от обучения параметров, но не является слепым итоговым тестом. Прямой фазовый расчёт сохраняет балансы. Для повторного использования сохранённого временного профиля применяйте интерполяцию одного температурного параметра и восстановление состава и давления по M2.1.

- Ноутбук и `chemar_results.sqlite` достаточны для повторного чтения таблиц, вывода графиков и загрузки траекторий. В архиве лежат D1–D4, обе проверочные группы, основные исторические таблицы и сериализованный ML-предиктор.
- Подбор выполнен для эффективных двухстадийных часов. Коэффициенты отдельной реакции из него не извлекаются. Прогноз проверен внутри исследованной области начальных условий.
- История остаётся в прежних каталогах CHEMAR. Список исходных файлов таблиц и их контрольных сумм доступен в `result_sources`. Для обучения использованы сохранённые траектории. Новые подробные эталоны рассчитаны только для отдельного слепого теста.

Для пересборки исторических таблиц и ноутбуков из корня CHEMAR:

```powershell
python scripts/chemar_research_data.py
python scripts/chemar_critical_audit.py
python scripts/chemar_blind_audit.py evaluate
python scripts/chemar_blind_metrics.py publish
python scripts/chemar_research_notebook.py
```

Команды слепого теста выше используют уже сохранённые эталоны, прогнозы и хронометраж. Последний скрипт сохраняет таблицы и графики в выполненных ячейках Jupyter. [Исполнение notebook через Jupyter NBClient](https://nbclient.readthedocs.io/en/latest/client.html)
""")
    code(r"""
display(query('SELECT name AS Таблица, path AS Источник FROM result_sources ORDER BY name').head(10))
print('Полный список:', query('SELECT COUNT(*) AS n FROM result_sources').iloc[0, 0], 'таблиц и документов с SHA-256')
conn.close()
""")
    execute_notebook(nb, NOTEBOOK)
    build_audit()


def build_audit():
    nb = nbf.v4.new_notebook(metadata={'kernelspec':{'display_name':'Python 3', 'language':'python', 'name':'python3'}})
    md = lambda text:nb.cells.append(nbf.v4.new_markdown_cell(text.strip()))
    code = lambda text:nb.cells.append(nbf.v4.new_code_cell(text.strip()))
    md(r"""
# CHEMAR. Критический аудит независимости и термодинамики

Проверяется сохранённая ML‑M2.1 из [основного ноутбука](CHEMAR.ipynb). Аудит использует ту же SQLite-базу. Он не переобучает модель и не запускает CHEMAR. Подробные формулы и расположение файлов приведены в [руководстве](../docs/CHEMAR_RESEARCH_GUIDE.md).
""")
    code(r"""
from pathlib import Path
import json, sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

base = Path.cwd()
db = next(p for p in (base/'chemar_results.sqlite', base/'notebooks/chemar_results.sqlite') if p.is_file())
conn = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)
def query(sql, params=()):
    return pd.read_sql_query(sql, conn, params=params)
protocol = json.loads(conn.execute("SELECT json FROM documents WHERE name='audit_protocol'").fetchone()[0])
plt.rcParams.update({'figure.dpi': 115, 'axes.spines.top': False, 'axes.spines.right': False})
""")
    md(r"""
## 1. Независимость состояний и независимость выбора модели

Идентификаторы вычислительных серий могут повторяться, поэтому сравниваются тройки $(T_0,\rho_0,\phi)$. По каждой координате применяется масштабирование на ширину исходной области, затем берётся расстояние $L_\infty$. Проверены D4, исходный каталог пилота, прежние обучения и валидации, внутренние дубли выборки и четыре блока CV.

Разные допуски D1–D4 соответствуют тем же 200 состояниям, поэтому являются парными версиями, а не независимыми выборками. Отсутствие дубликатов подтверждает разбиение по состояниям. Прежнее использование 118 состояний при анализе радикалов и выборе фазовой структуры ограничивает их статус финального теста. [Требования к разделению данных](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
""")
    code(r"""
checks = query('SELECT * FROM audit_integrity')
print(f"Пройдено: {checks.passed.sum()} из {len(checks)}. Допуск совпадения: {protocol['duplicate_tolerance']:.0e}.")
display(query('SELECT * FROM audit_split_summary').round(6))
display(checks.loc[~checks.check.str.startswith('Исторический план')].reset_index(drop=True))
""")
    code(r"""
splits = query('SELECT * FROM audit_split_cases')
fig, axes = plt.subplots(1, 2, figsize=(11,3.8), layout='constrained')
for cohort, p in splits.groupby('cohort'):
    axes[0].hist(p.min_D4_normalized, bins=np.linspace(0,.3,16), alpha=.6, label=cohort)
    axes[1].scatter(p.temperature_K, p.equivalence_ratio, c=np.where(p.outside_D4_convex_hull, '#b14c30', '#297e83'),
                    marker='^' if cohort=='boundary' else 'o', s=24, alpha=.72, label=cohort)
axes[0].set(xlabel='Нормированное расстояние до ближайшей точки D4', ylabel='Опытов')
axes[1].set(xlabel='Начальная температура, K', ylabel='φ')
axes[0].legend(frameon=False); axes[1].legend(frameon=False); plt.show()
print('Оранжевым отмечены состояния вне трёхмерной выпуклой оболочки D4. На графике показана проекция на T₀ и φ.')
""")
    md(r"""
## 2. Проверка фазового расчёта

При постоянном объёме проверяются масса, атомные плотности H/O/N, объёмная внутренняя энергия, идеальное EOS, диапазон термоданных, неотрицательность и монотонность T. Для сравнения энтропии используется одна термобаза и стандартное давление 101325 Па. Отдельно проверяется фазовая геометрия смеси с положительным содержанием N₂. Этот синтетический расчёт подтверждает баланс азота, область обучения ML по-прежнему ограничена исходными смесями.
""")
    code(r"""
thermo = query('SELECT * FROM audit_thermo_summary ORDER BY mode,cohort')
summary = thermo.groupby('mode', sort=False).agg(опытов=('cases','sum'), точек=('samples','sum'),
    масса=('mass_rel','max'), атомы=('atoms_rel','max'), энергия=('energy_rel','max'), EOS=('eos_rel','max'),
    балансы_прошли=('balances_passed','sum'), допустимость_прошла=('admissible_passed','sum'), энтропия_прошла=('entropy_passed','sum'))
display(summary)
display(pd.Series(protocol['limits'], name='Допуск').to_frame())
direct = query("SELECT * FROM audit_thermo_cases WHERE mode='direct_model'")
print(f"Максимальная абсолютная невязка энергии: {direct.energy_abs_J_m3.max():.3g} Дж/м³.")
print(f"Минимальный полный прирост энтропии: {direct.entropy_total_gain_J_m3_K.min():.3f} Дж/(м³·К).")
""")
    md(r"""
## 3. Реконструкция между экспортированными моментами

Линейная интерполяция каждого столбца даёт смесь будущего и текущего состояний, но при отдельно интерполированных T и p эта смесь может нарушить энергетическое уравнение и EOS. Восстановление из одного температурного параметра сначала интерполирует T, затем вычисляет состав на исходном отрезке M2.1 и давление по EOS. При равномерной сетке этот способ исправляет балансы при прежней ошибке интерполяции T. Адаптивная сетка сгущает точки по температурным отметкам вокруг фронта и узлов.
""")
    code(r"""
display(query('''SELECT mode AS Способ, MAX(T_max_delta_K) AS Макс_T_K,
                        MAX(C_max_delta_mol_m3) AS Макс_C_моль_м3
                 FROM audit_interpolation_difference GROUP BY mode ORDER BY mode'''))
examples = query('SELECT * FROM audit_thermo_examples WHERE experiment_id=9')
fig, axes = plt.subplots(1, 2, figsize=(11,3.7), layout='constrained')
names = {'direct_model':'Прямой расчёт', 'linear_export_2049':'Линейно по столбцам',
         'conservative_adaptive':'Адаптивно по T'}
for mode, part in examples.groupby('mode'):
    part = part.sort_values('time_us')
    axes[0].plot(part.time_us, np.maximum(part.energy_rel.abs(),1e-16), label=names[mode])
    axes[1].plot(part.time_us, np.maximum(part.eos_rel.abs(),1e-16), label=names[mode])
for ax, title in zip(axes, ('Энергия','Уравнение состояния')):
    ax.set(title=title, xlabel='Время, мкс', ylabel='Абсолютная относительная невязка', yscale='log')
    ax.grid(alpha=.17)
axes[0].legend(frameon=False); plt.show()
""")
    md(r"""
## 4. Что подтверждено

- Дубликатов начальных состояний и следов использования проверочных траекторий как обучающих меток ML не обнаружено. Текущие 118 состояний остаются проверочным набором, известным при разработке структуры.
- Прямой ML‑M2.1 и реконструкция через фазовую модель проверяются по одним физическим допускам.
- Выше разобран исторический аудит 118 состояний. Отдельный слепой эксперимент ниже проверяет сохранённую модель на новых начальных условиях.

Из корня проекта:
""")
    code(r"""
print('python scripts/chemar_critical_audit.py')
print('python scripts/chemar_research_notebook.py')
""")
    md(r"""
## 5. Слепая проверка замороженной ML‑M2.1

Перед запуском CHEMAR сохранены контрольные суммы модели, фазового предиктора, плана и прогнозов. Выборка состоит из полного скремблированного блока Соболя из 32 точек, шести новых точек на гранях и двенадцати на рёбрах. Проверка пересечения выполнялась по начальным условиям, без обращения к ошибкам модели. Детальная кинетика рассчитана с относительным допуском $10^{-9}$. При оценке не было переобучения, подгонки фазы или временного совмещения прогнозов с CHEMAR. [План и параметры](../output/dataset_chemar_blind_v1/plan.json) · [Свойства блоков Соболя](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)

В таблице «по опытам» процентили относятся к MAE одного опыта на 49 общих физических моментах фронта. В таблице «по точкам» они относятся к объединённым абсолютным ошибкам температуры в этих моментах. Время индукции обозначает первое достижение 3% эталонного подъёма температуры. Для граничной группы с 18 опытами P99 близок к максимуму и чувствителен к одиночному случаю.
""")
    code(r"""
available = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name='blind_extended_metrics'").fetchone())
if available:
    blind = json.loads(conn.execute("SELECT json FROM documents WHERE name='blind_protocol'").fetchone()[0])
    frozen_at = blind['lock']['registered_utc']
    print(f"Состояний: {blind['states']}. Ранее известные координаты: {blind['prior_states']}. "
          f"Минимальное нормированное расстояние до них: {blind['min_prior_distance']:.5f}.")
    print(f"Прогнозы зафиксированы: {frozen_at}. Старт CHEMAR: {blind['solver_started_utc']}.")
    print('SHA‑256 ML:', blind['model_sha256'])
    ext = query('SELECT * FROM blind_extended_metrics')
    groups = ['sobol','boundary','boundary_face','boundary_edge','all']
    view = ext[ext.group.isin(groups)]
    fields = ['group','scope','n','median','p95','p99','maximum']
    display(view[(view.channel == 'temperature_K') & view.scope.isin(['per_case_MAE','pointwise_absolute'])][fields].round(3))
    display(view[(view.scope == 'per_case_absolute') & view.channel.isin(['t03_error_pct','t03_error_ns'])][
        ['group','channel','n','median','p95','p99','maximum']].round(5))
else:
    print('Слепой тест появится после публикации таблиц blind_* в общем архиве.')
""")
    code(r"""
if available:
    chemistry = view[view.group.isin(['sobol','boundary']) & view.scope.eq('per_case_MAE') &
        view.channel.isin(['H2','O2','H2O','H','O','OH','HO2','H2O2'])]
    display(chemistry[['group','channel','median','p95','p99','maximum']].round(6))
    print('Единицы: моль/м³. Для HO₂ и H₂O₂ модель выдаёт ноль, поскольку эти вещества отсутствуют в фазовой геометрии.')
    phys = query("SELECT * FROM blind_thermodynamics")
    phys['pass_count'] = phys.balances_pass & phys.admissible_pass & phys.entropy_pass
    display(phys.groupby('mode').agg(опытов=('experiment_id','count'), пройдено=('pass_count','sum'),
        масса=('mass_rel','max'), элементы=('atoms_rel','max'), энергия=('energy_rel','max'),
        EOS=('eos_rel','max'), наибольшее_снижение_энтропии=('minimum_entropy_step_J_m3_K','min'),
        изменение_T_K=('T_delta_from_direct_K','max')))
""")
    md(r"""
### Последовательный хронометраж

Четыре контрольных состояния были выбраны по идентификаторам до оценки ошибок. На обоих путях формируется CSV из 2049 временных точек с температурой, давлением и восемью концентрациями в порядке CHEMAR. Время CHEMAR включает запуск, интегрирование, штатную выдачу и её преобразование в общий CSV. Время ML включает UV, проекцию фазового состава, регрессию, реконструкцию и запись того же CSV. Загрузка библиотек и коэффициентов вынесена из таймера. Для ML берётся медиана пяти повторов на каждом состоянии. Ускорение — медиана парных отношений, а не отношение времён параллельной генерации.
""")
    code(r"""
if available:
    times = query('SELECT * FROM blind_timing')
    display(times[['experiment_id','kind','outputs','chemar_total_s','ml_total_s','speedup']].round(4))
    print(f"Медианное ускорение: {times.speedup.median():.1f}×. Диапазон: {times.speedup.min():.1f}–{times.speedup.max():.1f}×.")
    ex = query('SELECT * FROM blind_example_curves')
    fig, axes = plt.subplots(1, 4, figsize=(13,3.6), layout='constrained', sharey=True)
    for ax, (case, series) in zip(axes, ex.groupby('experiment_id')):
        ax.plot(series.time_us, series.CHEMAR_K, label='CHEMAR', color='#203a48')
        ax.plot(series.time_us, series.ML_K, '--', label='Замороженная ML', color='#2a867d')
        ax.set(title=f"Опыт {case} · {series.kind.iloc[0]}", xlabel='Время, мкс')
        ax.grid(alpha=.16)
    axes[0].set_ylabel('T, K'); axes[0].legend(frameon=False, fontsize=8)
    plt.show()
""")
    md(r"""
## 6. Почему ошибся худший граничный опыт

Опыт выбирается по максимальной MAE температуры на фронте среди 18 граничных состояний. Слепой прогноз остаётся прежним. Для диагностики отдельно совмещаем его по эталонному моменту достижения 3% подъёма температуры, затем проверяем совмещение по 10%. При сравнении состава температура одинакова и давление восстанавливается по фазовой модели.
""")
    code(r"""
case_row = conn.execute("SELECT json FROM documents WHERE name='blind_worst_boundary'").fetchone()
if case_row:
    case = json.loads(case_row[0])
    p = case['parameters']
    print(f"Опыт {case['experiment_id']}: T₀={p['temperature_K']:.1f} K, ρ₀={p['density_kg_m3']:.5f} кг/м³, φ={p['equivalence_ratio']:.2f}.")
    print(f"Эталонный локальный нагрев вблизи максимума ошибки: {case['reference_local_rate_K_ns']:.3f} K/нс (секущая ±10 K).")
    print(f"Запаздывание: {case['delay_t03_ns']:.3f} нс на 3%, {case['delay_t10_ns']:.3f} нс на 10%; "
          f"дополнительное запаздывание между ними {case['delay_growth_t03_t10_ns']:.3f} нс.")
    print(f"Ширина 10–90%: CHEMAR {case['width_ref_ns']:.3f} нс, ML {case['width_ML_ns']:.3f} нс, "
          f"разность {case['width_relative_pct']:+.3f}%.")
    thermal = query("SELECT * FROM blind_worst_thermal WHERE window='front_03_97'")
    labels = {'as_scored':'Слепой прогноз','aligned_at_t03':'Совмещение по 3%',
        'aligned_at_t03_and_width':'Совмещение по 3% и масштабу ширины','aligned_at_t10':'Совмещение по 10%',
        'same_temperature':'Одинаковая температура · контроль'}
    thermal['Режим'] = thermal['mode'].map(labels)
    display(thermal[['Режим','mae_K','max_ae_K']].round(3))
    display(query('SELECT fraction,temperature_K,delay_ns,delay_after_t03_ns FROM blind_worst_markers').round(4))
""")
    code(r"""
if case_row:
    t = query("SELECT * FROM blind_worst_time")
    w = query("SELECT * FROM blind_worst_front")
    fig, axes = plt.subplots(2, 2, figsize=(11.5,6.1), layout='constrained')
    for col, title, color in [('CHEMAR_K','CHEMAR','#243848'),('ML_K','Замороженный ML','#b2543c'),
                              ('aligned_t03_K','Совмещён по 3%','#207d7d'),('aligned_t10_K','Совмещён по 10%','#756797')]:
        axes[0,0].plot(t.time_from_t03_ref_ns,t[col],label=title,color=color,
                       linestyle='--' if col=='aligned_t10_K' else '-')
    axes[0,0].set(xlabel='Время от эталонного t₀.₀₃, нс',ylabel='T, K')
    axes[0,0].legend(frameon=False,fontsize=7,loc='best')
    axes[0,1].plot(100*w.fraction,w.delay_ns,label='Исходное запаздывание',color='#b2543c')
    axes[0,1].plot(100*w.fraction,w.delay_after_t03_ns,label='Остаток после совмещения по 3%',color='#207d7d')
    axes[0,1].set(xlabel='Подъём T, %',ylabel='Δt при одинаковой T, нс')
    axes[0,1].axvspan(3,10,color='0.92'); axes[0,1].legend(frameon=False,fontsize=7)
    for ax, col, label in [(axes[1,0],'raw_temperature_error_K','Слепой прогноз'),
                            (axes[1,0],'t03_aligned_temperature_error_K','Совмещение по 3%'),
                            (axes[1,1],'t10_aligned_temperature_error_K','Совмещение по 10%')]:
        ax.plot(100*w.fraction,w[col],label=label)
        ax.set(xlabel='Эталонный подъём T, %',ylabel='Ошибка T, K')
    for ax in axes[1,:]:
        ax.axhline(0,color='.55',lw=.7); ax.legend(frameon=False,fontsize=7)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle(f"Временной разбор опыта {case['experiment_id']}")
    plt.show()
""")
    md(r"""
Общее опоздание складывается из запаздывания индукционной отметки и дополнительного запаздывания на участке 3–10%. После 10% модель проходит основную часть фронта почти с той же длительностью, что и CHEMAR. Поэтому нормировка длительности 10–90% мало помогает, а диагностическое совмещение по 10% резко уменьшает ошибку. Оба совмещения используют известный эталон и не входят в результат слепой проверки.

Для концентраций подписанная ошибка точно раскладывается на эффект совмещения по 3%, последующий эффект часов тепловыделения и структурную разность при одной температуре. MAE этих членов в общем случае не складываются. В тепловой части ML предсказывает время достижения температуры, поэтому геометрическая ошибка $C(T)$ влияет на концентрации и давление при заданной температуре. В оценке температурного запаздывания она отделена от ошибки часов.
""")
    code(r"""
if case_row:
    species = ['H2','O2','H2O','H','O','OH']
    c = query('SELECT * FROM blind_worst_components')
    display(c[['channel','abs_MAE','MAE_after_t03','MAE_at_same_T','nMAE_pct_at_same_T']].round(5))
    data = query('SELECT * FROM blind_worst_phase_curves')
    fig, axes = plt.subplots(2,3,figsize=(11.5,5.5),layout='constrained')
    for ax, name, label in zip(axes.flat,species,['H₂','O₂','H₂O','H','O','OH']):
        part = data[data.channel.eq(name)]
        ax.plot(part.temperature_K,part.CHEMAR,color='#243848',label='CHEMAR')
        ax.plot(part.temperature_K,part.M21,'--',color='#207d7d',label='Замороженная M2.1')
        ax.set(title=label,xlabel='Одинаковая T, K',ylabel='C, моль/м³')
        ax.grid(alpha=.15)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle(f"Фазовое сравнение в опыте {case['experiment_id']}")
    plt.show()
conn.close()
""")
    md(r"""
Диагностику можно повторить из корня проекта командами ниже. Новых расчётов CHEMAR и подгонки коэффициентов при этом нет.

```powershell
python scripts/chemar_blind_case_audit.py
python scripts/chemar_research_notebook.py
```
""")
    execute_notebook(nb, AUDIT_NOTEBOOK)


if __name__ == '__main__':
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
    if os.name == 'nt':
        # The kernel and its files are already closed. Skip Windows' late ZMQ handle teardown.
        os._exit(0)
