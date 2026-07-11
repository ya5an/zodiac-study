"""Верификация качества дат (PREREGISTRATION §8, Исправление 11).

Сверка полных дат рождения Wikidata с независимым источником — Nobel Prize API.
Порог: расхождение полной даты > 2% -> расследование до продолжения анализа.

Выход: results/tables/date_verification.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    nobel = json.load(open(ROOT / "data" / "raw" / "nobel_laureates.json"))
    rows = []
    for l in nobel.get("laureates", []):
        wd = l.get("wikidata", {}).get("id")
        bd = l.get("birth", {}).get("date", "")
        if wd and bd and "00" not in bd.split("-")[1:]:
            rows.append({"person": wd, "nobel_date": bd})
    nob = pd.DataFrame(rows).drop_duplicates("person")

    df = pd.read_parquet(ROOT / "data" / "processed" / "dataset.parquet",
                         columns=["person", "year", "month", "day"])
    merged = nob.merge(df, on="person", how="inner")
    merged["wd_date"] = (merged["year"].astype(str) + "-"
                         + merged["month"].astype(str).str.zfill(2) + "-"
                         + merged["day"].astype(str).str.zfill(2))
    merged["match"] = merged["wd_date"] == merged["nobel_date"]
    mismatches = merged[~merged["match"]]
    rate = 1 - merged["match"].mean()
    print(f"пересечение Nobel x Wikidata (1900-1990, precision=день): {len(merged)}")
    print(f"расхождений полной даты: {len(mismatches)} ({rate:.2%})")
    if len(mismatches):
        print(mismatches[["person", "nobel_date", "wd_date"]].head(20).to_string(index=False))

    out = ROOT / "results" / "tables" / "date_verification.csv"
    summary = pd.DataFrame([{"source": "nobel_api", "n_matched": len(merged),
                             "n_mismatch": len(mismatches),
                             "discrepancy_rate": rate,
                             "threshold": 0.02,
                             "passed": rate <= 0.02}])
    summary.to_csv(out, index=False)
    mismatches.to_csv(ROOT / "results" / "tables" / "date_mismatches.csv", index=False)


if __name__ == "__main__":
    main()
