# zodiac-study: эмпирическая проверка связи «знак зодиака → профессия»

Методологически строгий тест гипотезы о том, что распределение знаков зодиака среди известных представителей разных профессий отличается от ожидаемого при сезонной рождаемости их когорт.

Подход научно-скептический: предрегистрация гипотез до анализа, контроль на сезонную
рождаемость и relative age effect, отрицательные контроли, поправка на множественные
сравнения, открытые данные и код. См. `PREREGISTRATION.md`.

## Источник данных

**QLever SPARQL** (https://qlever.dev/api/wikidata) — высокопроизводительный SPARQL-движок
по полному дампу Wikidata (актуальность индекса на момент сбора: 2026-07-08).

Решение об источнике (2026-07-11): исходно планировался HuggingFace-датасет
`philippesaade/wikidata` («Вариант B» в `../02_plan_revision.md`), но его реальный объём
оказался 1.84 ТБ трафика (оценка ~20 GB в плане была ошибочной), данные — сентября 2024,
а чтение чанков упирается в 1.8 GB RAM машины. QLever даёт те же поля (включая
timePrecision, calendarModel, rank) по 5.0 млн людей с дневной точностью даты рождения,
данные свежее, сбор занимает минуты. Деградация SPARQL, упомянутая в ревизии плана,
относится к официальному WDQS-эндпоинту, а не к QLever.

## Структура

- `PREREGISTRATION.md` — предрегистрированные гипотезы и критерии (фиксируется ДО анализа)
- `src/` — пайплайн: сбор → контроль сезонности → очистка → маппинг знаков → анализ
- `data/raw`, `data/interim` — не версионируются; воспроизводятся скриптами `src/01`, `src/02`
- `data/processed` — финальные датасеты
- `results/` — таблицы и графики
- `tests/` — unit-тесты (границы знаков и др.)

## Воспроизведение

```bash
uv venv .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python -m pytest tests/            # 47 тестов: границы знаков, GCMH, ожидания
.venv/bin/python src/01_fetch_wikidata.py    # ~15-30 мин, ~2 GB трафика (QLever)
.venv/bin/python src/02_fetch_controls.py    # сезонный контроль (OWID/HMD)
.venv/bin/python src/03_clean_merge.py       # очистка, юлианские даты, страны, знаки
.venv/bin/python src/04_occupation_taxonomy.py  # P106 -> домены Pantheon
.venv/bin/python src/05_analysis_primary.py  # конфирматорные H1-H4
.venv/bin/python src/06_analysis_robustness.py  # подвыборки + H-RAE
.venv/bin/python src/07_negative_controls.py # отрицательные контроли (~40 мин)
.venv/bin/python src/08_verify_dates.py      # сверка дат с Nobel API
.venv/bin/python src/09_triangulation.py     # Transfermarkt / Nobel / EveryPolitician
```

Результаты: `results/REPORT.md`, таблицы в `results/tables/`, графики в `results/figures/`.
