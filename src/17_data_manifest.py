"""Генерация DATA_MANIFEST.md: SHA256 и размеры всех входов, от которых зависят результаты.

Зачем: QLever-индекс и часть внешних источников — живые, поэтому «открытые данные
и код» без зафиксированных хешей не воспроизводимы. Манифест фиксирует, на каких
именно байтах получены результаты.

Уровни:
- versioned — в Git; достаточно для шагов 05–07, 10–14, 16, 18;
- external  — data/raw, скачиваются src/00_fetch_external.py (шаги 04, 08, 09);
- prep      — data/raw из живого QLever (шаги 01, 03); нужны только для пересборки
              data/processed, воспроизвести побайтово нельзя.

`--check` сверяет файлы с текущим DATA_MANIFEST.md: отсутствие или несовпадение
versioned/external — ошибка, отсутствие prep — предупреждение.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TARGETS = [  # (уровень, путь, назначение)
    ("versioned", "data/processed/dataset.parquet", "шаг 03"),
    ("versioned", "data/processed/dataset_categorized.parquet", "шаг 04; вход анализа"),
    ("versioned", "data/processed/occupation_taxonomy.csv", "шаг 04; вход анализа"),
    ("versioned", "data/processed/seasonal_births.parquet", "шаг 02; сезонный контроль"),
    ("versioned", "data/reference/country_iso3.parquet", "страна → ISO3 (анализ, шаг 15)"),
    ("versioned", "data/reference/country_continent.parquet", "страна → континент (шаг 06)"),
    ("versioned", "data/reference/country_overrides.csv", "доп. сопоставления стран (NLD, DNK)"),
    ("versioned", "data/reference/qlever_index.json", "состояние сервера при начале сбора"),
    ("versioned", "data/reference/taxonomy_review.csv", "проверенные назначения, шаг 16"),
    ("versioned", "data/reference/owid_births_monthly.csv", "вход шага 02"),
    ("versioned", "data/manual_occupation_map.csv", "шаг 04"),
    ("versioned", "data/zodiac_profession_hypotheses.csv", "шаг 10"),
    ("versioned", "PREREGISTRATION.md", "протокол"),
    ("external", "data/raw/pantheon_person_2020.csv.bz2", "шаг 04"),
    ("external", "data/raw/transfermarkt_players.csv", "шаг 09"),
    ("external", "data/raw/nobel_laureates.json", "шаги 08, 09"),
    ("external", "data/raw/everypolitician_countries.json", "индекс для 00"),
    ("external", "data/raw/everypolitician_persons.parquet", "шаг 09"),
    ("prep", "data/raw/place_country.parquet", "шаги 01, 03"),
    ("prep", "data/raw/occupation_labels.parquet", "шаги 01, 04"),
    ("prep", "data/raw/qlever_people_*.parquet", "шаг 01 (хеш по всем годам)"),
]


def sha256_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for path in paths:
        if len(paths) > 1:
            h.update(path.name.encode() + b"\0")
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def resolve(rel: str) -> list[Path]:
    return sorted(ROOT.glob(rel)) if "*" in rel else [ROOT / rel]


def nrows(paths: list[Path]) -> str:
    if len(paths) > 1:
        return f"{len(paths)} файлов"
    path = paths[0]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return str(pq.ParquetFile(path).metadata.num_rows)
    if path.suffix == ".csv":
        with open(path, "rb") as f:
            return str(sum(1 for _ in f) - 1)
    return "-"


def generate() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    index = json.loads((ROOT / "data/reference/qlever_index.json").read_text())
    collected = date.fromisoformat(index["collection_date_utc"])
    lines = [
        "# DATA_MANIFEST",
        "",
        f"Сгенерировано: {date.today().isoformat()}, базовый git {commit},",
        "скриптом `src/17_data_manifest.py` (перегенерировать после любого",
        "изменения данных; проверка: `python src/17_data_manifest.py --check`).",
        "",
        "Уровни: **versioned** — в Git; **external** — скачиваются",
        "`src/00_fetch_external.py` с проверкой хеша; **prep** — выгрузка QLever",
        f"(живой индекс, выгрузка {collected} UTC), побайтово не",
        "воспроизводится и нужна только для пересборки data/processed.",
        "Происхождение и лицензии справочников — `data/reference/README.md`.",
        "",
        "| уровень | файл | строк | назначение | SHA256 |",
        "|---|---|---|---|---|",
    ]
    for level, rel, purpose in TARGETS:
        paths = resolve(rel)
        if not paths or not paths[0].exists():
            sys.exit(f"нет файла {rel}: манифест генерируется по полному набору входов")
        lines.append(f"| {level} | {rel} | {nrows(paths)} | {purpose} | "
                     f"`{sha256_files(paths)}` |")
    lines.append("")
    (ROOT / "DATA_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def check() -> None:
    expected = {}
    for line in (ROOT / "DATA_MANIFEST.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 5 and cells[0] in ("versioned", "external", "prep"):
            expected[cells[1]] = (cells[0], cells[4].strip("`"))
    errors = 0
    for rel, (level, digest) in expected.items():
        paths = resolve(rel)
        if not paths or not paths[0].exists():
            status = "ОТСУТСТВУЕТ"
            errors += level != "prep"
        elif sha256_files(paths) != digest:
            status = "ХЕШ НЕ СОВПАДАЕТ"
            errors += 1
        else:
            status = "ok"
        print(f"{status:>17}  [{level}] {rel}")
    if errors:
        sys.exit(f"{errors} обязательных входов отсутствуют или изменены")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="сверить файлы с манифестом")
    check() if ap.parse_args().check else generate()


if __name__ == "__main__":
    main()
