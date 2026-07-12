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

- `PREREGISTRATION.md` — предрегистрированные гипотезы и критерии (v1.0 + амендменты;
  Amendment 2 — пост-хок self-audit с перечнем отклонений и исправлений)
- `src/` — пайплайн: сбор → контроль сезонности → очистка → маппинг знаков → анализ
- `data/raw`, `data/interim` — не версионируются; воспроизводятся скриптами `src/01`, `src/02`
- `data/processed` — финальные датасеты (хеши — в `DATA_MANIFEST.md`)
- `results/` — таблицы и графики
- `tests/` — unit-тесты: границы знаков, статистическое ядро, dedupe/парсинг/таксономия

## Воспроизводимость: важная оговорка

QLever-индекс Wikidata обновляется, поэтому повторный запуск `src/01` в другой день
даст немного другую выборку. Точная воспроизводимость обеспечивается уровнем
`data/processed`: SHA256 всех финальных датасетов зафиксированы в `DATA_MANIFEST.md`,
версии зависимостей запинены в `requirements.txt`. Анализ (шаги 05+) детерминирован
относительно `data/processed`.

Известная особенность источника: литерал `timeValue` в RDF/QLever уже нормализован
в григорианский календарь; `calendarModel` — только метка календаря ввода.
Конвертировать такие даты повторно нельзя (см. Amendment 2 в PREREGISTRATION.md).

## Воспроизведение

```bash
uv venv .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python -m pytest tests/            # тесты: знаки, GCMH, dedupe, таксономия
.venv/bin/python src/01_fetch_wikidata.py    # ~15-30 мин, ~2 GB трафика (QLever)
.venv/bin/python src/02_fetch_controls.py    # сезонный контроль (OWID/HMD) + межгодовая дисперсия
.venv/bin/python src/03_clean_merge.py       # очистка, дедупликация, страны, знаки
.venv/bin/python src/04_occupation_taxonomy.py  # P106 -> домены Pantheon
.venv/bin/python src/05_analysis_primary.py  # конфирматорные H1-H4
.venv/bin/python src/06_analysis_robustness.py  # подвыборки + H-RAE
.venv/bin/python src/07_negative_controls.py # отрицательные контроли (~40 мин)
.venv/bin/python src/08_verify_dates.py      # сверка дат с Nobel API
.venv/bin/python src/09_triangulation.py     # Transfermarkt / Nobel / EveryPolitician
.venv/bin/python src/10_exploratory_battery.py  # 36 фольклорных пар (exploratory)
.venv/bin/python src/13_sensitivity.py       # сенситивити S1-S5 (обещания пререга)
.venv/bin/python src/14_internal_baseline.py # внутренний бейзлайн + RAE-декомпозиция
.venv/bin/python src/15_julian_spotcheck.py  # спот-чек юлианского загрязнения (сеть)
.venv/bin/python src/16_taxonomy_validation.py  # валидация таксономии (100 QID)
.venv/bin/python src/17_data_manifest.py     # перегенерация DATA_MANIFEST.md
.venv/bin/python src/18_boundary_discontinuity.py  # разрывы на границах знаков + бейзлайн без спортсменов
```

Результаты: `results/REPORT.md`, таблицы в `results/tables/`, графики в `results/figures/`.

## Лицензия и цитирование

Код — MIT (`LICENSE`); данные наследуют условия источников (Wikidata CC0,
OWID/HMD CC BY). Цитирование — `CITATION.cff`.
