# zodiac-study: эмпирическая проверка связи «знак зодиака → профессия»

**Коротко.** Связан ли знак зодиака с профессией? На 2,6 млн биографий из Wikidata
практически значимой связи не нашлось.

- Общая связь знака и профессии статистически различима, но очень слаба:
  V Крамера = 0,007 при заранее заданном пороге 0,05.
- Все четыре проверенных утверждения (Лев — актёры, Овен — военные, Овен — спортсмены,
  Рыбы — музыка и искусство) дали отклонения меньше порога практической значимости
  (отношение шансов 1,10).
- Метод способен находить настоящие эффекты. Для проверки заранее выбрали известный: дети,
  родившиеся сразу после даты отсечки, по которой детей делят на возрастные группы, — самые
  старшие в своей группе, и они чаще пробиваются в профессиональный спорт. Расчёт это
  показал: в Великобритании футболистов, родившихся в сентябре–ноябре, на 32% больше
  ожидаемого, в Японии родившихся в апреле–июне — на 44% больше, а хоккеистов в Канаде,
  родившихся в январе–марте, — на 17%. Отсечки там в разное время года (сентябрь, апрель,
  январь), поэтому одним знаком зодиака такой избыток не объяснить.

![Отношения шансов для четырёх утверждений с 95%-ми интервалами. Все интервалы лежат внутри зоны от 1/1,10 до 1,10](results/figures/H2-H4_odds_ratios.png)

*Серая зона — отношение шансов от 1/1,10 до 1,10, порог задан до анализа. Неравномерность
рождений в течение года учтена: ожидаемое число рассчитано по месячной рождаемости той же
страны и десятилетия. Два отклонения статистически различимы, но малы. Избыток Овнов среди
спортсменов согласуется с датами возрастного отбора (см. следующий график). Причина
небольшого отклонения у Рыб не установлена.*

![Отношения шансов для Овна среди спортсменов: Великобритания 0,934, Япония 1,027, остальные страны 1,063](results/figures/H3_Aries_athletes_by_country.png)

*Если бы дело было в знаке, следовало бы ожидать похожего эффекта везде. Но в
Великобритании, где отсечка 1 сентября, Овнов среди спортсменов меньше ожидаемого, а в
остальных странах — больше. В Японии отсечка попадает внутрь знака, и для Овна целиком
отличие от 1 не установлено. Интервал для Великобритании немного выходит за серую зону. Для
остальных стран отсечка 1 января принята условно, без учёта вида спорта и эпохи. Это
разведочный анализ, проведённый после основного.*

![Япония по дням: до 2 апреля спортсменов родилось меньше ожидаемого, со 2 апреля — больше; у остальных людей такого скачка нет](results/figures/H3_Japan_athletes_daily.png)

*Япония по дням. С 21 марта по 1 апреля спортсменов родилось на 28% меньше ожидаемого,
а со 2 по 19 апреля — на 24% больше. Перелом приходится на дату отсечки внутри одного знака,
а у остальных японцев из Wikidata его нет. Проверка разведочная, добавлена после просмотра
результатов (поправка 11 в `PREREGISTRATION.md`).*

**In English.** Is your zodiac sign linked to your profession? We tested this on
2.6 million Wikidata biographies, with hypotheses and thresholds written down in advance
and with controls for birth seasonality. The overall association is statistically
detectable but negligible (Cramér's V = 0.007 against a preset threshold of 0.05), and all
four sign–profession claims fall within the preset equivalence range (odds ratio
1/1.10 to 1.10). The method can detect real effects. A control check planned in advance
looked for a known one: children born just after the age-group cutoff date are the oldest in
their group and reach professional sport more often. Births exceeded expectations by 32% for
UK footballers in September–November, 44% for Japanese footballers in April–June and 17% for
Canadian ice hockey players in January–March. The cutoffs fall in different seasons
(September, April, January), so a single zodiac sign cannot explain the excess. The results
apply to people notable enough for Wikidata, not to the general population. The
documentation is in Russian; this project was made with substantial help from AI
(see «Роль ИИ» below).

## Как устроено исследование

Дизайн: гипотезы и пороги зафиксированы до анализа, контроль сезонной рождаемости
и эффекта относительного возраста (relative age effect, RAE), позитивный
и отрицательные контроли, поправка на множественные сравнения, открытые данные
и код. См. `PREREGISTRATION.md`; что именно подтверждает история git, а что нет, —
в поправке 10.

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

Проверено на Python 3.14.4. Окружение создаётся стандартными средствами Python:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Затем по порядку:

```bash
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

**Если обновился Nobel API.** Его выгрузку нельзя закрепить за версией. Когда данные
изменятся, шаг 00 предупредит об этом, а `src/17_data_manifest.py --check` завершится
с ошибкой «ХЕШ НЕ СОВПАДАЕТ» для `data/raw/nobel_laureates.json`. Это ожидаемо, если других
несовпадений нет. От выгрузки зависят только шаги 08 и 09. Чтобы получить опубликованный отчёт,
пропустите их: их таблицы уже есть в Git. Остальные расчёты можно продолжать.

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

## Роль ИИ

Проект сделан с существенным участием ИИ:

- **Код, расчёты и тексты** подготовлены вместе с ИИ-ассистентом. Он указан
  соавтором в 48 из 51 коммита до версии 1.8 включительно.
- **Набор из 36 популярных утверждений** собран с помощью ИИ по семи астрологическим
  сайтам.
- **Классификация профессий:** 52 из 100 проверенных назначений оценила ИИ-модель.
  В отчёте её оценки показаны отдельно.
- **Ревью** в `results/review_*` по большей части выполнены с участием ИИ-агентов. Это внутренняя
  проверка, а не независимое рецензирование людьми.

## Персональные данные

В `data/processed` лежат 3 195 457 записей о людях из Wikidata: номер записи, дата рождения,
пол, страна, профессии и, для 2 827 525 человек, имя. Это открытые данные, но среди этих людей
есть и живые, а у многих нет статьи в Википедии. Даты смерти не собирались.

- Данные нужны только для сводной статистики. Выводов об отдельных людях исследование не делает.
- В датах и профессиях возможны ошибки источника. Исправлять их лучше в самой Wikidata:
  здесь хранится снимок от 29 ноября 2026 года, он не обновляется автоматически.
- О проблеме с записью в этом репозитории можно сообщить
  [через обращения на GitHub](https://github.com/ya5an/zodiac-study/issues). Они видны всем,
  поэтому указывайте только номер записи в Wikidata (`Q…`), без лишних личных сведений.

## Лицензия и источники данных

Код — MIT (`LICENSE`). Данные наследуют условия источников (`DATA_LICENSE.md`). Условия OWID, HMD, Pantheon,
Transfermarkt, EveryPolitician и Nobel Prize API сверены с их страницами 28 декабря 2026 года.

| Источник | Условия | Что лежит в репозитории |
|---|---|---|
| Wikidata | CC0 | очищенная выборка: имена, даты рождения, профессии |
| Our World in Data / Human Mortality Database | CC BY 4.0 | месячная рождаемость |
| [Pantheon](https://pantheon.world/data/permissions) | CC BY-SA 4.0 | названия профессий и доменов в таксономии и в `dataset_categorized.parquet` |
| [Transfermarkt](https://huggingface.co/datasets/ngeorgea/transfermarkt-player-scores) (набор на Hugging Face) | CC0 1.0 | только сводные результаты |
| [EveryPolitician](https://everypolitician.org/) | CC BY-NC 4.0 (некоммерческое использование) | только сводные результаты |
| [Nobel Prize API](https://www.nobelprize.org/about/developer-zone-2/) | CC0 и [правила сайта](https://www.nobelprize.org/about/terms-of-use-for-api-nobelprize-org-and-data-nobelprize-org/) | сводные результаты и список расхождений дат |

Исходные файлы Pantheon, Transfermarkt, EveryPolitician и Nobel в репозиторий не входят:
их скачивает `src/00_fetch_external.py`.

Правила Nobel Prize API важнее CC0, если они расходятся: нельзя намеренно искажать данные, вводить
в заблуждение, порочить людей и создавать впечатление, что проект одобрен Nobel Prize Outreach.
Это исследование с Nobel Prize Outreach не связано.

Для Pantheon источник просит ссылаться на работу: Yu, A. Z., et al. (2016).
Pantheon 1.0, a manually verified dataset of globally famous biographies.

## Цитирование

См. `CITATION.cff`.
