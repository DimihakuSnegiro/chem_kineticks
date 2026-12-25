# Очистка рабочего каталога CHEMAR

Удалены временные прогоны и устаревший датасет на 512 расчётов. Освобождено
**2,15 ГиБ**. Все пути ниже указаны относительно корня проекта.

## Удалённые данные

| Путь | Содержимое |
|---|---|
| `build-cpp17/dataset-smoke-v1/` | Пробный запуск генератора датасета |
| `build-cpp17/pilot-lhs-n1qro1uw/` | Предварительная серия на 64 начальных состояниях |
| `build-cpp17/smoke-batch-ce64247603ef4f09bc61e8a4f9d5cecc/` | Пробный пакетный запуск |
| `build-cpp17/verify-batch-lnsahhdb/` | Тесты пакетного режима и замеры производительности |
| `datasets/raw/hydrogen_oxygen_nitrogen_v1_species/.checkpoints/` | Контрольные точки прерванного диагностического пилота |
| `datasets/raw/hydrogen_oxygen_nitrogen_v1_species/.work/` | Рабочие файлы этого пилота |
| `datasets/raw/hydrogen_oxygen_nitrogen_v1_species/trajectories/` | Траектории диагностического пилота |
| `datasets/raw/hydrogen_oxygen_nitrogen_v1_species/reaction_rates/` | Скорости реакций диагностического пилота |
| `output/detailed_kinetics/` | Старый датасет на 512 экспериментов по механизму из 18 реакций |

## Сохранённые данные

- [Полный датасет на 3616 основных экспериментов](../datasets/raw/hydrogen_oxygen_nitrogen_v1_calibrated/manifest.json) по механизму из 19 реакций.
- [Исходные расчёты сходимости](../archive/chemar_convergence/hydrogen_oxygen_nitrogen_v1/convergence/) и [сравнение настроек интегратора](../datasets/raw/hydrogen_oxygen_nitrogen_v1_calibrated/convergence_candidate/).
- [Отчёт о сходимости диагностического пилота](../archive/chemar_convergence/hydrogen_oxygen_nitrogen_v1_species/convergence_report.json) и его метаданные.
- Сборка CHEMAR в `build-cpp17/`, включая `chemar.exe`, файлы CMake и зависимости.

Перед удалением проверены абсолютные пути папок. После удаления проверено,
что указанные папки отсутствуют и сохранённые результаты и сборка доступны.
