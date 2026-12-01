# zodiac-study: эмпирическая проверка связи «знак зодиака → профессия»


Дизайн: гипотезы и пороги зафиксированы до анализа, контроль сезонной рождаемости
и эффекта относительного возраста (relative age effect, RAE), позитивный
и отрицательные контроли, поправка на множественные сравнения, открытые данные
и код. См. `PREREGISTRATION.md`.

Граница применимости: выборка — люди, заметные для Wikidata (2 604 152 биографии,
преимущественно мужчины, западный и современный перекос); выводы не переносятся
на население в целом. Итоги и ограничения — `results/REPORT.md`.

## Источник данных

**QLever SPARQL** (https://qlever.dev/api/wikidata) — высокопроизводительный SPARQL-движок
по Wikidata. **Актуальный расчёт выполнен на выгрузке 29 ноября 2026 года (UTC).**
QLever указал базовый RDF-дамп от 10 августа 2026 года с живыми обновлениями.
Метаданные сервера сохранены в `data/reference/qlever_index.json`. Интервал
рождения участников исследования остался 1900–1990 включительно.

### Обозначения

- `P…` — свойства Wikidata, `Q…` — её элементы (QID, например Q55 — Нидерланды).
- P106 — род занятий, P569 — дата рождения, P19 — место рождения, P27 — гражданство,
  P21 — пол, P17 — страна (для места рождения).
- sitelinks — число статей об элементе в проектах Wikimedia.
- Pantheon — база известных людей MIT Media Lab (pantheon.world) с укрупнённой
  классификацией профессий (≈100 профессий, 8 доменов); P106 сводится к ней
  в `src/04_occupation_taxonomy.py`.

## Структура

- `PREREGISTRATION.md` — предрегистрированные гипотезы и критерии (v1.0 + поправки;
  Поправка 2 (Amendment 2) — постфактум-самопроверка с перечнем отклонений и исправлений)
- `src/` — пайплайн: сбор → контроль сезонности → очистка → маппинг знаков → анализ
- `data/reference` — версионируемые справочники (ISO3, континенты, снимок OWID); см. `data/reference/README.md`
- `data/raw`, `data/interim` — не версионируются: внешние снимки скачивает `src/00` с проверкой
  хешей, выгрузку QLever — `src/01`
- `data/processed` — финальные датасеты (хеши всех входов — в `DATA_MANIFEST.md`)
- `results/` — таблицы и графики
- `tests/` — unit-тесты: границы знаков, статистическое ядро, dedupe/парсинг/таксономия

## Воспроизводимость: важная оговорка

QLever-индекс Wikidata обновляется, поэтому повторный запуск `src/01` в другой день
даст немного другую выборку. Точная воспроизводимость обеспечивается уровнем
`data/processed` и `data/reference` (оба в Git) плюс внешними снимками, которые
`src/00` скачивает по закреплённым URL/ревизиям с проверкой SHA256. Все хеши —
в `DATA_MANIFEST.md`, версии зависимостей запинены в `requirements.txt`.
Все статистические расчёты детерминированы относительно этих входов.
Ориентир для сверки версии 1.8 — 91 годовая выгрузка, 3 195 457 человек
после очистки и 2 604 152 участника после отбора по профессии и дате.

Nobel Prize API (шаги 08, 09) и статьи Википедии (шаг 15) обновляются.
Манифест сверяет выгрузку Nobel. Результаты проверки статей фиксируются
в `results/tables/julian_spotcheck.csv` вместе с номерами ревизий.

Известная особенность источника: литерал `timeValue` в RDF/QLever уже нормализован
в григорианский календарь; `calendarModel` — только метка календаря ввода.
Конвертировать такие даты повторно нельзя (см. Amendment 2 в PREREGISTRATION.md).

## Воспроизведение

### A. Воспроизведение опубликованных результатов (из чистого checkout)

```bash
uv venv .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python -m pytest tests/            # тесты: знаки, статядро, dedupe, таксономия
.venv/bin/python src/00_fetch_external.py    # Pantheon, Transfermarkt, Nobel, EveryPolitician (~5 мин)
.venv/bin/python src/17_data_manifest.py --check  # все входы совпадают с манифестом
.venv/bin/python src/02_fetch_controls.py    # сезонный контроль из снимка OWID в data/reference
.venv/bin/python src/05_analysis_primary.py  # конфирматорные H1-H4
.venv/bin/python src/06_analysis_robustness.py  # подвыборки + H-RAE
.venv/bin/python src/07_negative_controls.py # отрицательные контроли, 200 перестановок
.venv/bin/python src/08_verify_dates.py      # сверка дат с Nobel API
.venv/bin/python src/09_triangulation.py     # Transfermarkt / Nobel / EveryPolitician
.venv/bin/python src/10_exploratory_battery.py  # 36 популярных утверждений (exploratory)
.venv/bin/python src/11_anomaly_investigation.py  # расследование аномалий набора (Козерог/инженеры и др.)
.venv/bin/python src/12_seasonality_shape.py # форма сезонности: население (OWID) vs Wikidata
.venv/bin/python src/13_sensitivity.py       # сенситивити S1–S6 и строгие H1–H4 без календарно-рисковых когорт
.venv/bin/python src/14_internal_baseline.py # внутренний бейзлайн + RAE-декомпозиция
.venv/bin/python src/15_julian_spotcheck.py --replay  # та же выборка и те же ревизии Википедии (нужна сеть)
.venv/bin/python src/16_taxonomy_validation.py  # валидация таксономии (100 QID)
.venv/bin/python src/18_boundary_discontinuity.py  # диагностика формы у границ знаков + бейзлайн без спортсменов
.venv/bin/python src/19_calendar_diagnostics.py  # разведочные проверки, поправка 9
.venv/bin/python src/20_report.py                # сборка results/REPORT.md
.venv/bin/python src/21_notebooks.py             # исполнение ноутбуков и экспорт HTML
```

Для проверки одного отчёта достаточно версионируемых файлов и команды `.venv/bin/python src/20_report.py --check`. Для небольшого рабочего каталога без старых снимков Parquet можно использовать поверхностное клонирование (`git clone --depth 1`).

Шаг 02 пересобирает `data/processed/seasonal_births.parquet` побайтово так же,
как в Git; его можно пропустить.

### B. Новый сбор данных (результаты будут отличаться)

Запускайте сбор в чистом checkout. Шаг 01 возобновляет незавершённую
выгрузку по существующим годовым файлам. Отдельный каталог для каждого
снимка исключает смешение разных дат.

```bash
.venv/bin/python src/00_fetch_external.py    # внешние источники, включая Pantheon для шага 04
.venv/bin/python src/01_fetch_wikidata.py --geography    # люди, места, профессии, P298 и P30
.venv/bin/python src/02_fetch_controls.py --refresh  # текущая версия OWID
.venv/bin/python src/03_clean_merge.py       # очистка, дедупликация, страны, знаки
.venv/bin/python src/04_occupation_taxonomy.py  # P106 -> домены Pantheon
# далее шаги 05+ как в разделе A. Для новой выборки на шаге 15 опустите --replay. Затем:
.venv/bin/python src/17_data_manifest.py     # перегенерация DATA_MANIFEST.md
```

Результаты: `results/REPORT.md`, таблицы в `results/tables/`, графики в `results/figures/`.

## Лицензия и цитирование

Код — MIT (`LICENSE`); данные наследуют условия источников (Wikidata CC0,
OWID/HMD CC BY). Цитирование — `CITATION.cff`.
