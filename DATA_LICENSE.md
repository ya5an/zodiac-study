# Условия использования данных

Лицензия MIT (`LICENSE`) относится только к коду. Данные и производные от них таблицы
наследуют условия источников.

| Источник | Условия | Файлы в репозитории |
|---|---|---|
| Wikidata | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | `data/processed/dataset.parquet`, `data/reference/country_iso3.parquet`, `data/reference/country_continent.parquet` |
| Our World in Data / Human Mortality Database | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `data/reference/owid_births_monthly.csv`, `data/processed/seasonal_births.parquet` |
| [Pantheon](https://pantheon.world/data/permissions) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | названия профессий и доменов в `data/processed/dataset_categorized.parquet`, `data/processed/occupation_taxonomy.csv`, `data/manual_occupation_map.csv`, `data/reference/taxonomy_review.csv`, `results/tables/taxonomy_validation.csv` |

Остальные таблицы в `results/` — сводные результаты и проверки по этим и внешним
источникам. Условия внешних источников (Transfermarkt, EveryPolitician, Nobel Prize API)
и рекомендуемая ссылка на Pantheon приведены в `README.md`, раздел «Лицензия и источники данных».
