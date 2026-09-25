# data/reference — версионируемые справочники

Небольшие снимки, которые нужны анализу, но не создаются шагами пайплайна
из `data/processed`. Хранятся в Git, хеши — в `DATA_MANIFEST.md`.

| файл | содержание | источник, дата | лицензия |
|---|---|---|---|
| `country_iso3.parquet` | QID страны → ISO 3166-1 alpha-3, метка | Wikidata (P298), снимок 2026-07-11 | CC0 |
| `country_continent.parquet` | QID страны → QID континента | Wikidata (P30), снимок 2026-07-11 | CC0 |
| `owid_births_monthly.csv` | среднесуточные рождения по месяцам, страна × год | Our World in Data `births-per-month-annual` (данные HMD), выгрузка 2026-07-11 | CC BY 4.0, © Our World in Data / Human Mortality Database |

Оговорка о происхождении: оба справочника Wikidata были выгружены вместе с сырьём
шага 01, но запрос, которым они получены, в репозитории не сохранился. Файлы
зафиксированы как есть; повторная выгрузка из живого Wikidata может отличаться.

`src/02_fetch_controls.py` по умолчанию читает `owid_births_monthly.csv` отсюда;
`--refresh` скачивает текущую версию OWID в `data/raw` — это новый сбор данных,
а не воспроизведение.
