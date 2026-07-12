"""Генерация DATA_MANIFEST.md: SHA256 и размеры ключевых артефактов данных.

Зачем: QLever-индекс — живой (перезапуск src/01 в другой день даст другую выборку),
поэтому «открытые данные и код» без зафиксированных хешей не воспроизводимы.
Манифест фиксирует, на каких именно байтах получены результаты; при публикации
data/processed/*.parquet должны быть выложены (git LFS / Zenodo) с этими хешами.
"""

import hashlib
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

TARGETS = [
    "data/processed/dataset.parquet",
    "data/processed/dataset_categorized.parquet",
    "data/processed/occupation_taxonomy.csv",
    "data/processed/seasonal_births.parquet",
    "data/manual_occupation_map.csv",
    "data/zodiac_profession_hypotheses.csv",
    "PREREGISTRATION.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nrows(path: Path) -> str:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return str(pq.ParquetFile(path).metadata.num_rows)
    if path.suffix == ".csv":
        with open(path, "rb") as f:
            return str(sum(1 for _ in f) - 1)
    return "-"


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    lines = [
        "# DATA_MANIFEST",
        "",
        f"Сгенерировано: {date.today().isoformat()}, git {commit},",
        "скриптом `src/17_data_manifest.py` (перегенерировать после любого",
        "изменения данных).",
        "",
        "Источник сырья: QLever SPARQL https://qlever.dev/api/wikidata,",
        "индекс Wikidata от 2026-07-08, выгрузка 2026-07-11 (см. data/raw/fetch.log).",
        "QLever-индекс обновляется; точное воспроизведение сырья невозможно —",
        "воспроизводимость обеспечивается данными data/processed с хешами ниже.",
        "",
        "| файл | строк | SHA256 |",
        "|---|---|---|",
    ]
    for rel in TARGETS:
        p = ROOT / rel
        lines.append(f"| {rel} | {nrows(p)} | `{sha256(p)}` |")
    lines.append("")
    (ROOT / "DATA_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
