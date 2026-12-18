"""Recreate the thematic CHEMAR notebooks from the preserved research archive."""

import argparse
import asyncio
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

from chemar_research.paths import ROOT, archive_path


STUDIES = [
    dict(slug='01_solver_and_pilot', title='Детальный решатель, сходимость и пилот',
         theory=r'$C_i$ — молярная концентрация, моль/м³. Для стехиометрической матрицы $\nu$ баланс записывается как $\dot C=\nu\omega$. Умножение на матрицу элементного состава $B$ даёт $B\dot C=B\nu\omega=0$. В замкнутом адиабатическом объёме $\sum_i C_iu_i(T)=U_0$. Дифференцирование даёт $\dot T=-\sum_i u_i\dot C_i/\sum_i C_i\,du_i/dT$. Здесь $u_i$ в Дж/моль, $T$ в K, $t$ в с.',
         hypothesis='Ошибку фазовой отметки можно отделить от погрешности температуры после её совмещения. Раздельная проверка шагового и нелинейного допусков позволяет диагностировать численный вклад.',
         method='Решатель и термобаза сравнивались на одинаковых состояниях. Пилот содержит обучающие, валидационные, тестовые и контрольное состояния. Исторический Fortran используется для сверки, а актуальный эталон формируется C++.',
         reports=['docs/CPP_BASELINE.md','docs/CONVERGENCE_AUDIT.md','docs/REFERENCE_AUDIT.md','docs/PILOT.md','docs/PILOT_RESULTS.md','docs/PILOT_ARRHENIUS_AND_BOUNDARIES.md','docs/PILOT_MODEL_SPEC.md','docs/PILOT_CASE51_EDGE_CORRECTION.md'],
         table='pilot_comparison', metric='front_T_mae_median_K', category='model_id', units='K',
         limitation='На стыках термоданных текущая проверка видит несколько численных корней инверсии. Это воспроизводится и старым бинарником. Пилот из десяти тестовых опытов ограничивает оценку хвостов.',
         conclusion='Раздельные допуски и фазовая диагностика нужны для интерпретации ошибок фронта. Старыми сравнительными данными следует пользоваться с учётом протокола сверки.'),
    dict(slug='02_surrogate_and_sampling', title='Суррогат, размер выборки и точность CHEMAR',
         theory=r'Для $N$ пар $\operatorname{MAE}=N^{-1}\sum_i|y_i-\hat y_i|$, $\operatorname{RMSE}=[N^{-1}\sum_i(y_i-\hat y_i)^2]^{1/2}$. При сравнении допусков состояние $(T_0,\rho_0,\phi)$ фиксировано и в каждой паре меняется только режим решателя. Ускорение $S_i=t_{\mathrm{CHEMAR},i}/t_{\mathrm{ML},i}$ безразмерно.',
         hypothesis='Повышение точности эталона и расширение выборки могут влиять на разные части ошибки. Измерение на тех же состояниях позволяет различить эти эффекты.',
         method='Сравнивались полиномы, RBF и MLP при изменении объёма и покрытия обучения. D1–D4 используют одно множество состояний. Старые 118 траекторий формируют отдельный контроль с разбором Соболя и границ.',
         reports=['docs/BASELINE_INDEPENDENT_VALIDATION.md','docs/CHEMAR_APPROXIMATION_STUDY.md','docs/CHEMAR_PRECISION_PHASE_TIMING.md','notebooks/archive/dataset_chemar_learning_v1/REPORT.md','notebooks/archive/dataset_chemar_precision_v1/REPORT.md','notebooks/archive/dataset_chemar_independent_v1/REPORT.md'],
         table='precision_models', metric='front_T_mae_K_median', category='method', units='K',
         limitation='Сохранены сравнения, в которых MLP проигрывает RBF и полиному. Ускорение зависит от протокола экспорта и размера выхода.',
         conclusion='Точность эталона заметно влияет на регрессию фронта. Показатели качества нужно разделять по покрытию и режиму сравнения.'),
    dict(slug='03_thermochemistry_and_phase', title='Обратимость, радикалы и фазовая геометрия',
         theory=r'При идеальном газе $a_i=C_iRT/p^\circ$ и $Q=\prod_i a_i^{\nu_i}$. Из $\Delta_rG=\Delta_rG^\circ+RT\ln Q=0$ следует $K=\exp(-\Delta_rG^\circ/RT)$. На отрезке $C=C_0+q\Delta C$ энергетическое замыкание даёт $q(T)=(U_0-C_0^{\mathsf T}u(T))/(\Delta C^{\mathsf T}u(T))$. $q$ и $Q/K$ безразмерны. В M2.1 инверсия действует отдельно на каждом отрезке.',
         hypothesis='Обратимость улучшает равновесие. Расширение видового набора и изменение промежуточной геометрии проверяются отдельно.',
         method='Последовательно исследованы M0, M1, наборы радикалов, линейная M2 и кусочно-линейная M2.1. Сравнение составов использует одну абсолютную температуру и 513 точек. Диагностические узлы по известной траектории отделены от узлов, предсказанных из начального состояния.',
         reports=['docs/PILOT_DISSOCIATION_FIT.md','docs/PILOT_HEAT_RELEASE_FIT.md','docs/CHEMAR_REVERSIBLE_REACTION.md','notebooks/archive/dataset_chemar_radical_phase_v1/REPORT.md','notebooks/archive/dataset_chemar_m2_arrhenius_v1/REPORT.md','notebooks/archive/dataset_chemar_m21_v1/REPORT.md'],
         table='m2_m21_phase', metric='median', category='model', units='%',
         limitation='Совпадение конечного равновесия не фиксирует геометрию фронта. Для некоторых радикалов у M2.1 остаётся существенная ошибка температуры пика.',
         conclusion='M2 не прошла порог 5%. У M2.1 достаточно одного промежуточного узла для основных компонентов на сохранённой проверочной выборке.'),
    dict(slug='04_inverse_kinetics', title='Аррениус и идентифицируемость эффективных коэффициентов',
         theory=r'Модель скорости $k(T)=AT^n e^{-E_a/(RT)}$ переписывается относительно $T_*=1100$ K: $\ln k=\ln k_*+n\ln(T/T_*)-(E_a/R)(T^{-1}-T_*^{-1})$. Параметры оцениваются по $\min_\theta\sum_i w_i r_i(\theta)^2$. SVD якобиана невязок обнаруживает направления малой чувствительности. $E_a$ измеряется в Дж/моль, $n$ безразмерен, размерность $A$ зависит от данного закона скорости.',
         hypothesis='Успешное восстановление на синтетике проверяет обратную реализацию. Перенос на детальную кинетику отдельно проверяет пригодность замыкания.',
         method='Использовались индивидуальные и совместные подгонки, разные веса, профиль по энергии активации, подгонка по суррогату и независимое сравнение на 118 состояниях.',
         reports=['docs/PILOT_TWO_STAGE_FIT.md','docs/CHEMAR_GLOBAL_ARRHENIUS.md','notebooks/archive/dataset_chemar_arrhenius_v1/REPORT.md','notebooks/archive/dataset_chemar_m21_arrhenius_v1/REPORT.md'],
         table='inverse_svd', metric='condition', category='fit', units='безразм.',
         limitation='Общий параметр энергии достигает границы поиска. Индивидуальные подгонки существенно различаются и плохо переносятся. Фазовая точность при одинаковой T не гарантирует точные часы.',
         conclusion='Отрицательный результат единого закона Аррениуса мотивирует разделение индукции и тепловыделения.'),
    dict(slug='05_phase_clock_and_ml', title='Индукция, тепловой закон и ML параметров',
         theory=r'Пусть $s=(T-T_0)/(T_{\rm UV}-T_0)$ и $z=-\ln(1-s)$. Положительный закон $dz/dt=\exp(g(s,x_0))$ даёт $t(s)=\tau+\int_{z_a}^{z(s)}e^{-g}\,dz$. $\tau$ и $t$ в секундах, $z,s$ безразмерны. При замене временной карты $C(T)$ остаётся прежней.',
         hypothesis='Индукционное опоздание и длительность фронта требуют отдельных параметров. ML оценивается против общего закона, обученного на тех же 200 состояниях.',
         method='Сначала сравнивались законы на 12 состояниях. Затем на D4 предсказывались параметры индукции и коэффициенты сплайна скорости. Валидация по четырём блокам не включает подробную проверочную выборку.',
         reports=['notebooks/archive/dataset_chemar_m21_two_stage_v1/REPORT.md','docs/CHEMAR_RESEARCH_GUIDE.md'],
         table='ml_case_errors', metric='front_T_K_mae', category='model', units='K',
         limitation='Параметры эффективных часов не являются константами элементарной реакции. 118 состояний уже были известны на этапе выбора структуры.',
         conclusion='На одинаковом D4 раздельная параметризация ML снижает медианную ошибку температуры фронта до 9,29 K на Соболе и 8,19 K на границах.'),
    dict(slug='06_blind_test_and_thermo_audit', title='Слепой тест, физические балансы и граничный опыт',
         theory=r'Энергия $U_V=\sum_i C_i u_i(T)$ и давление $p=RT\sum_i C_i$ нелинейны как функции совместно интерполируемых столбцов. Поэтому после интерполяции одной координаты $T$ состав вычисляется на фазовом отрезке, затем восстанавливается $p$. Расстояние для проверки дублей $d_\infty=\max_j |x_j-y_j|/(b_j-a_j)$ безразмерно.',
         hypothesis='Предварительно сохранённые прогнозы можно проверить на новых состояниях без подбора. Межузловая реконструкция должна сохранять те же физические балансы.',
         method='Замороженный пакет проверен на 32 новых точках Соболя и 18 новых границах. Хронометраж отдельный последовательный. Для опыта 43 выполняются диагностические совмещения отметок, применяемые только после слепой оценки.',
         reports=['docs/CHEMAR_RESEARCH_GUIDE.md'], table='blind_case_errors', metric='front_T_K_mae', category='cohort', units='K',
         limitation='При 18 граничных состояниях P99 близок к максимуму. Экспортная погрешность относительно ML отличается от ошибки модели относительно CHEMAR.',
         conclusion='Все 50 опытов прошли проверку балансов. Граничный случай 43 главным образом запаздывает по индукции и раннему тепловому участку. Подробные графики и проверочные таблицы дополнительно находятся в CHEMAR_AUDIT.ipynb.'),
]


def portable_links(text: str, source: Path) -> str:
    """Resolve the relative Markdown links of a preserved report from notebooks/."""
    def replace(match: re.Match) -> str:
        prefix, target = match.groups()
        if '://' in target or target.startswith(('#', '/')):
            return match.group(0)
        path, sep, anchor = target.partition('#')
        absolute = Path(os.path.abspath(source.parent / path))
        if absolute.is_relative_to(ROOT):
            absolute = archive_path(absolute.relative_to(ROOT).as_posix())
        return prefix + Path(os.path.relpath(absolute, ROOT / 'notebooks')).as_posix() + sep + anchor + ')'
    return re.sub(r'(\]\()([^ )]+)\)', replace, text)


def study_cells(item: dict) -> list:
    """Build a study narrative with code that reads exact historical results."""
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    name = item['title']
    narrative = f"""# {name}

## Цель исследования
Проверить выводы этапа «{name}» по сохранённым численным результатам и проследить переход к следующему этапу.

## Физическая теория и математическая постановка
{item['theory']}

## Вывод формул и размерности
Вычисления следуют из приведённых балансов и преобразований. Относительная ошибка определяется по отношению к указанному эталонному масштабу. В графике ниже единица измерения показателя — {item['units']}.

## Исследовательская гипотеза
{item['hypothesis']}

## Обоснование метода и описание данных
{item['method']}
Состав наборов, единицы и правила разбиения приведены в [реестре](../datasets/README.md). В ячейках используются сохранённые метрики. Решатель и обучение при выполнении ноутбука не запускаются.

## Алгоритм и программная реализация
1. Открыть неизменяемый архив результатов.
2. Выбрать сохранённую таблицу и показатель.
3. Сопоставить распределения только внутри указанного протокола. Далее приведены исходные отчёты с полным контекстом.
"""
    snippet = f"""
from pathlib import Path
import sys
root = next(directory for directory in (Path.cwd(), *Path.cwd().parents)
            if (directory / 'chemar_research').is_dir())
sys.path.insert(0, str(root))
from chemar_research.archive import table
from IPython.display import display
import matplotlib.pyplot as plt

table_name = {item['table']!r}
rows = table(table_name)
metric, group = {item['metric']!r}, {item['category']!r}
selection = {{
    'precision_models': ("dataset == 'D4' and group == 'sobol'", 'D4 · 100 состояний Соболя'),
    'm2_m21_phase': ("scope == 'train' and quantity == 'H2O' and metric == 'nmae_pct'", 'H₂O · 12 обучающих траекторий · одинаковая температура'),
    'ml_case_errors': ("cohort == 'sobol'", '100 состояний Соболя · одинаковое физическое время'),
}}
if table_name in selection:
    expression, title = selection[table_name]
    rows = rows.query(expression)
else:
    title = {item['title']!r}
shown = [c for c in (group, 'cohort', 'scope', 'fit', 'metric', metric) if c in rows]
shown = list(dict.fromkeys(shown))
display(rows[shown].head(20))
series = [(str(k), v[metric].dropna().to_numpy()) for k,v in rows.groupby(group)]
series = [(k,v) for k,v in series if len(v)]
fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained', dpi=125)
if all(len(values) == 1 for _, values in series):
    ax.scatter([values[0] for _, values in series], range(1, len(series) + 1), color='#195083')
else:
    ax.boxplot([v for _, v in series], orientation='horizontal', showfliers=True,
               medianprops={{'color': '#195083', 'linewidth': 1.6}})
ax.set_title(title)
ax.set_yticks(range(1, len(series)+1), [k for k,_ in series])
ax.set_xlabel(metric + ' · ' + {item['units']!r})
ax.grid(axis='x', alpha=.22)
plt.show()
"""
    cells = [md(narrative), code(snippet.strip()), md(f"""## Графики, анализ ошибок и физическая интерпретация

График показывает опубликованные значения по группам для подписанного протокола. Если доступно одно сводное значение на группу, оно показано отдельной точкой. Точки за усами — выбросы по правилу 1,5 межквартильного размаха. Если исходная таблица содержит агрегаты, диаграмма описывает распределение агрегатов, поэтому её нельзя трактовать как распределение по отдельным опытам.

## Ограничения
{item['limitation']}

## Научные выводы
{item['conclusion']}

## Первичные материалы этапа

Ниже сохранены постановки, численные таблицы и промежуточные выводы исходных расчётов. Несовпадающие настройки сравнения сохраняют исходные определения.
""")]
    for name in dict.fromkeys(item['reports']):
        path = ROOT / name
        original = path
        if name.startswith('notebooks/archive/'):
            original = ROOT / 'output' / path.relative_to(ROOT / 'notebooks/archive')
        if not path.is_file():
            raise FileNotFoundError(path)
        cells.append(md(f'### Архивный материал · {path.stem}\n\n' + portable_links(path.read_text(encoding='utf-8-sig'), original)))
    if item['table'] == 'blind_case_errors':
        cells.extend([
            md("""## Почему опыт 43 оказался худшим на границе

При одинаковом времени в начале фронта ML сначала отстаёт от CHEMAR. Совмещение по $t_{0.03}$ снимает начальное запаздывание, но модель дополнительно теряет 6,43 нс до $t_{0.10}$. При сравнении составов при одинаковой температуре исключается ошибка часов. Профили H₂O и OH показывают оставшийся вклад фазовой геометрии, включая более выраженные локальные расхождения для радикала. Совмещение выполнялось после раскрытия результатов и служит диагностикой."""),
            code("""front = table('blind_worst_front')
phase = table('blind_worst_phase_curves')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained', dpi=125)
for column, label in (
    ('raw_temperature_error_K', 'Исходный прогноз'),
    ('t03_aligned_temperature_error_K', 'Совмещение по t₀.₀₃'),
    ('t10_aligned_temperature_error_K', 'Совмещение по t₀.₁₀'),
):
    axes[0].plot(front.temperature_K, front[column], label=label)
axes[0].set(xlabel='Температура CHEMAR, K', ylabel='Ошибка температуры, K',
            title='Ошибка динамики фронта')
for channel, label, colour in (('H2O', 'H₂O', '#195083'), ('OH', 'OH', '#b5541e')):
    component = phase[phase.channel == channel]
    scale = abs(component.CHEMAR).max()
    axes[1].plot(component.temperature_K, component.CHEMAR / scale,
                 color=colour, label=f'{label}, CHEMAR')
    axes[1].plot(component.temperature_K, component.M21 / scale, '--',
                 color=colour, label=f'{label}, M2.1')
axes[1].set(xlabel='Общая температура, K', ylabel='C / max(C CHEMAR), безразм.',
            title='Состав при одинаковой температуре')
for ax in axes:
    ax.grid(alpha=.22)
    ax.legend()
plt.show()
display(table('blind_worst_markers'))"""),
        ])
    return cells


def build(execute: bool = True) -> None:
    metadata = {'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'}}
    links = '\n'.join(f"- [{s['title']}]({s['slug']}.ipynb)" for s in STUDIES)
    overview = nbformat.v4.new_notebook(metadata=metadata, cells=[nbformat.v4.new_markdown_cell(f"""# CHEMAR. Оглавление исследования

Научная задача — воспроизвести термохимическое состояние и динамику фронта водородно-кислородной смеси при постоянном объёме. Критерии включают состав, фазу фронта, температуру равновесия, физические балансы и время расчёта.

{links}

- [Сводный выполненный ноутбук](CHEMAR.ipynb)
- [Критический аудит и опыт №43](CHEMAR_AUDIT.ipynb)
- [Термодинамическая согласованность и температурная инверсия](thermodynamic_consistency.ipynb)
- [Реестр данных](../datasets/README.md)
- [Руководство и воспроизводимость](../README.md)

Повторное выполнение тематических ноутбуков использует уже рассчитанные таблицы. История включает неудовлетворительные модели, а слепая выборка используется только для проверки.
""")])
    nbformat.write(overview, ROOT/'notebooks/00_overview.ipynb')
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for study in STUDIES:
        notebook = nbformat.v4.new_notebook(metadata=metadata, cells=study_cells(study))
        if execute:
            with TemporaryDirectory(prefix='chemar-thematic-') as directory:
                os.environ['JUPYTER_RUNTIME_DIR'] = directory
                NotebookClient(notebook, kernel_name='python3', timeout=90,
                               resources={'metadata':{'path':str(ROOT)}}).execute(
                                   env=dict(os.environ, IPYTHONDIR=directory))
        nbformat.validate(notebook)
        path = ROOT/'notebooks'/f"{study['slug']}.ipynb"
        nbformat.write(notebook, path)
        print(path.name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-only', action='store_true')
    build(not parser.parse_args().source_only)
    if os.name == 'nt':
        os._exit(0)
