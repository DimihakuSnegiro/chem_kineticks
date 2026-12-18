# Исторический указатель результатов CHEMAR

Адреса ниже отражают структуру рабочего каталога на момент публикации. Каноническое расположение определяется по [карте переноса](../../docs/layout_aliases.json).

# Автоматически генерируемые результаты CHEMAR

Новые запуски записывают сюда результаты по собственному пути. Исторические имена ниже сохранены как адреса чтения для замороженных протоколов. Основной вход в исследования — [оглавление ноутбуков](../notebooks/00_overview.ipynb). Канонические данные и модели описаны в [реестре](../datasets/README.md) и [карте переноса](../docs/layout_aliases.json).

[Ноутбук с основными результатами и ML-экспериментом](../notebooks/CHEMAR.ipynb) · [Ноутбук аудита](../notebooks/CHEMAR_AUDIT.ipynb) · [Руководство](../docs/CHEMAR_RESEARCH_GUIDE.md) · [Объединённые данные](../notebooks/chemar_results.sqlite)

## Фазовые модели

| Этап | Что открыть |
|---|---|
| **M2.1** | [Последний отчёт и графики](dataset_chemar_m21_v1/REPORT.md) · [Сводные ошибки](dataset_chemar_m21_v1/summary.csv) · [Код](../scripts/chemar_m21.py) |
| **Кинетика M2.1** | [Идентификация Аррениуса и проверка динамики](dataset_chemar_m21_arrhenius_v1/REPORT.md) · [Коэффициенты](dataset_chemar_m21_arrhenius_v1/coefficients.json) |
| **Две стадии M2.1** | [Индукция и скорость тепловыделения](dataset_chemar_m21_two_stage_v1/REPORT.md) · [Коэффициенты](dataset_chemar_m21_two_stage_v1/model.json) |
| **Слепой тест ML‑M2.1** | [Метрики и графики в ноутбуке](../notebooks/CHEMAR_AUDIT.ipynb) · [Зафиксированный протокол](dataset_chemar_blind_v1/preregistered.json) · [Архив замороженной модели](dataset_chemar_blind_v1/frozen_ml_m21.zip) |
| M2, линейная траектория | [Структурная проверка](dataset_chemar_m2_arrhenius_v1/REPORT.md) · [Код](../scripts/chemar_m2.py) |
| M1, обратимая реакция | [Отчёт](../docs/CHEMAR_REVERSIBLE_REACTION.md) · [Результаты](dataset_chemar_reversible_v1/summary.csv) |
| M0, необратимая реакция | [Обратная задача Аррениуса](dataset_chemar_arrhenius_v1/REPORT.md) · [Коэффициенты](dataset_chemar_arrhenius_v1/coefficients.json) |

## Данные и суррогат

| Материал | Что открыть |
|---|---|
| D4 и независимая выборка | [Файл D4](dataset_chemar_precision_v1/datasets/D4.npz) · [План и начальные состояния](dataset_chemar_precision_v1/plan.json) · [Методика](../docs/CHEMAR_PRECISION_PHASE_TIMING.md) |
| Замороженный суррогат | [Параметры базовой модели](../models/chemar_baseline_v1.json) · [Архив фазового суррогата](chemar_phase_gp_d4_v1.zip) |
| Радикалы и фазовые отметки | [Отчёт о UV-равновесии и прогнозе времени](dataset_chemar_radical_phase_v1/REPORT.md) |
| Независимая проверка базового суррогата | [Описание](../docs/BASELINE_INDEPENDENT_VALIDATION.md) |

## Рабочие папки

- `src/`, `scripts/` и `chemar_dataset/` содержат код решателя и исследований.
- `data/` и `models/` содержат термоданные и зафиксированные параметры.
- `docs/` содержит математические постановки и отчёты по прежним этапам. Каталоги расчётов в `output/` сохраняют адреса, используемые скриптами и ссылками.
- В `tmp/chart_work/` собраны пять прежних временных каталогов `.chart-data-*` из корня проекта. Их имена и содержимое сохранены.
