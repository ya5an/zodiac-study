# DATA_MANIFEST

Сгенерировано: 2026-09-26, git 99e3e84,
скриптом `src/17_data_manifest.py` (перегенерировать после любого
изменения данных; проверка: `python src/17_data_manifest.py --check`).

Уровни: **versioned** — в Git; **external** — скачиваются
`src/00_fetch_external.py` с проверкой хеша; **prep** — выгрузка QLever
(индекс Wikidata от 2026-07-08, выгрузка 2026-07-11), побайтово не
воспроизводится и нужна только для пересборки data/processed.
Происхождение и лицензии справочников — `data/reference/README.md`.

| уровень | файл | строк | назначение | SHA256 |
|---|---|---|---|---|
| versioned | data/processed/dataset.parquet | 3077976 | шаг 03 | `401d9d814d86a29e8c507a88684af3921d77c7cf9df5409d8848e359cacb65e8` |
| versioned | data/processed/dataset_categorized.parquet | 3077976 | шаг 04; вход анализа | `38a052f4fa61a60021c182f9895658a23bf965670f1cf1692c5823898e037b4c` |
| versioned | data/processed/occupation_taxonomy.csv | 12872 | шаг 04; вход анализа | `80b60a950559388a94c0814d6388f22276320fac3fecb3246fd2a32282110206` |
| versioned | data/processed/seasonal_births.parquet | 5064 | шаг 02; сезонный контроль | `ca8d9f00e3836545e683fd951d8f6f80be5ef529aa488d744649323513478d6f` |
| versioned | data/reference/country_iso3.parquet | 275 | страна → ISO3 (анализ, шаг 15) | `0c3fd1b831f4f26a7b1cf8958ee59a209faa92f0c25d40bf46ac3e0789e95ab8` |
| versioned | data/reference/country_continent.parquet | 278 | страна → континент (шаг 06) | `cf6ae620fab05b117267bdc37bb751eeff1ecbdf0bd65c541bf15d0e5042d72e` |
| versioned | data/reference/country_overrides.csv | 2 | доп. сопоставления стран (NLD, DNK) | `a74eb07ac4b3c0dce2eaa09d454db8659bd584974a8475cec1fcfae0771b59a3` |
| versioned | data/reference/owid_births_monthly.csv | 3979 | вход шага 02 | `ed5298d7d6e885acb7b3683cea44ef399d0c3bfaae155694435b69396f329c89` |
| versioned | data/manual_occupation_map.csv | 202 | шаг 04 | `42376024abed7a2278375499f5f7846447e34350490dfdd7dee10e7bf6fae41f` |
| versioned | data/zodiac_profession_hypotheses.csv | 36 | шаг 10 | `1c3d1a1151ea5765957ca97e8108d404339283ee92d6b522e3314d8812be0921` |
| versioned | PREREGISTRATION.md | - | протокол | `3ae6f4a3927ed683ea500d0eaff9447fbdb8285b2e5bce1977b7a10455afe43c` |
| external | data/raw/pantheon_person_2020.csv.bz2 | - | шаг 04 | `c32c2034bd9f7bbf12ad4f27ab1e381b41568a509b46484e417825f390503e99` |
| external | data/raw/transfermarkt_players.csv | 48380 | шаг 09 | `3bfb1a6c7bf95eaebb7c9950499ad6499e0bb279a21ff3f97287379dc53c43e3` |
| external | data/raw/nobel_laureates.json | - | шаги 08, 09 | `354e74e82a1172cc1a00c6cdc8951fc00c199cc8306376105a6a0d04042c06dd` |
| external | data/raw/everypolitician_countries.json | - | индекс для 00 | `368b46673874f492b73b1d90d20b7e7d222b10703d6b3063f6f3bade12fd0d25` |
| external | data/raw/everypolitician_persons.parquet | 43975 | шаг 09 | `2e65badf4cb800828a9521fa0e21e4519ad80413bc96761069940ec9004d128c` |
| prep | data/raw/place_country.parquet | 307041 | шаги 01, 03 | `2b3d3fe0f6b15e3795f5d57990303e68c7df8b0cf87909604ed472a3b807a1f2` |
| prep | data/raw/occupation_labels.parquet | 19153 | шаги 01, 04 | `6a3d1c214f20c052722c9723986bc0fcab28a1436591a0585fa9ca495e73b96c` |
| prep | data/raw/qlever_people_*.parquet | 91 файлов | шаг 01 (хеш по всем годам) | `f9ec21fc5faab8cedf9f35961ee5f53f426a013442f149af35b9101d64739df9` |
