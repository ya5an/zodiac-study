# DATA_MANIFEST

Сгенерировано: 2026-11-30, базовый git 6930a6d,
скриптом `src/17_data_manifest.py` (перегенерировать после любого
изменения данных; проверка: `python src/17_data_manifest.py --check`).

Уровни: **versioned** — в Git; **external** — скачиваются
`src/00_fetch_external.py` с проверкой хеша; **prep** — выгрузка QLever
(живой индекс, выгрузка 2026-11-29 UTC), побайтово не
воспроизводится и нужна только для пересборки data/processed.
Происхождение и лицензии справочников — `data/reference/README.md`.

| уровень | файл | строк | назначение | SHA256 |
|---|---|---|---|---|
| versioned | data/processed/dataset.parquet | 3195457 | шаг 03 | `bd3df5e1764288898c589c18cd54ed45e408510f88272dbb78516efe3c7c8977` |
| versioned | data/processed/dataset_categorized.parquet | 3195457 | шаг 04; вход анализа | `deccd59f70b15ea794284492061aa10ddd7d48eaf162391991814b491c033399` |
| versioned | data/processed/occupation_taxonomy.csv | 13359 | шаг 04; вход анализа | `e36f7bc5382aca43a478d177f4450c552641268d936bf88b4fbfb1d378237335` |
| versioned | data/processed/seasonal_births.parquet | 5064 | шаг 02; сезонный контроль | `9f465167ad5d2836a3a518bdd3e6757269ff4fb9e356614d59acfc21fca43b54` |
| versioned | data/reference/country_iso3.parquet | 274 | страна → ISO3 (анализ, шаг 15) | `7c052cbc9df47be5b601c3d582670fa1a1fe1a8af366da4b6df9de0163f624ac` |
| versioned | data/reference/country_continent.parquet | 269 | страна → континент (шаг 06) | `94130856992de4611c582adca041fd129944e79da89a0ccc49779e0463c688f1` |
| versioned | data/reference/country_overrides.csv | 2 | доп. сопоставления стран (NLD, DNK) | `a74eb07ac4b3c0dce2eaa09d454db8659bd584974a8475cec1fcfae0771b59a3` |
| versioned | data/reference/qlever_index.json | - | состояние сервера при начале сбора | `20517a36334e0234aed85ace6cb42afa49a1e1c5bb60e04c717d20509dc79d78` |
| versioned | data/reference/taxonomy_review.csv | 152 | проверенные назначения, шаг 16 | `276120f180f2a962a42e85c19656394a6a78b644ddba71bbb22b22462a6661ab` |
| versioned | data/reference/owid_births_monthly.csv | 3982 | вход шага 02 | `dc510eb29eb07b6507083ee8b824464dcfaf6b99595a80dab7088d5f558a6b5d` |
| versioned | data/manual_occupation_map.csv | 202 | шаг 04 | `42376024abed7a2278375499f5f7846447e34350490dfdd7dee10e7bf6fae41f` |
| versioned | data/zodiac_profession_hypotheses.csv | 36 | шаг 10 | `1c3d1a1151ea5765957ca97e8108d404339283ee92d6b522e3314d8812be0921` |
| versioned | PREREGISTRATION.md | - | протокол | `c302288a6443991f6b662158a2fdbe178f149d9ab0278241d7aae18516ee5ec2` |
| external | data/raw/pantheon_person_2020.csv.bz2 | - | шаг 04 | `c32c2034bd9f7bbf12ad4f27ab1e381b41568a509b46484e417825f390503e99` |
| external | data/raw/transfermarkt_players.csv | 50149 | шаг 09 | `ea3a3903eda7d40cbf265b3e470307ea60622d7d03a7de06a055b2f1d36bc727` |
| external | data/raw/nobel_laureates.json | - | шаги 08, 09 | `b7d78c6bc1cf466d1c19dcbcabf2ae8e285b1a4e7fa70c03f6c4c0d4048b30fc` |
| external | data/raw/everypolitician_countries.json | - | индекс для 00 | `368b46673874f492b73b1d90d20b7e7d222b10703d6b3063f6f3bade12fd0d25` |
| external | data/raw/everypolitician_persons.parquet | 43975 | шаг 09 | `2e65badf4cb800828a9521fa0e21e4519ad80413bc96761069940ec9004d128c` |
| prep | data/raw/place_country.parquet | 314390 | шаги 01, 03 | `872ae6f0e4b527121d60e9cc83299d46db0dad04a00c91593a3dfa48d6b6f538` |
| prep | data/raw/occupation_labels.parquet | 19798 | шаги 01, 04 | `28af9e429a83b3372376552667a7c60cc92cdb8ad0db6c9a9bfe3d3cf9315e3f` |
| prep | data/raw/qlever_people_*.parquet | 91 файлов | шаг 01 (хеш по всем годам) | `001cf6c3d17391bd49266d7e2723b93370d458636f251c8c028097a24a389f68` |
