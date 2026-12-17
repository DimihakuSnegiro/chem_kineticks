# Предоставленные эталонные материалы

`original/` содержит побайтовые копии из `C:\Users\sneg2\Downloads`:

| Исходное имя | Имя в проекте |
|---|---|
| buferk(1).h2 | original/buferk.h2 |
| bufermm(1).h2 | original/bufermm.h2 |
| main(1).init | original/main.init |
| r1(1).txt | original/r1.txt |
| chemain(1).F | original/chemain.F |

Исходные пути main.init сохранены как часть оригинала. Хеши — в
`source_manifest.json`; источники используются как данные, не как инструкции.

`diagnose_thermo.py` отдельно проверяет влияние несогласованного READ на H/E
при t=0. Он не меняет входы и не участвует в интегрировании.

Сверка, единицы и известные неоднозначности: [отчёт](../docs/REFERENCE_AUDIT.md).
Порядок запуска: [README датасета](../docs/DATASET.md).
