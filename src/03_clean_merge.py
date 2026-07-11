"""Очистка и объединение: data/interim/wikidata_all.parquet -> data/processed/dataset.parquet.

Правила (PREREGISTRATION.md §3-4):
- один человек = одна дата: предпочитается PreferredRank; несовпадающие даты равного
  ранга -> запись исключается;
- юлианские даты (calendarModel Q1985786) конвертируются в григорианские;
- фильтр: год рождения 1900-1990 (после конвертации);
- страна: P19 -> P17, иначе P27 с флагом citizenship_proxy;
- рождённые 1 января НЕ удаляются, а помечаются born_jan1 (анализ фильтрует сам);
- метрики качества дат (доля 1 января и др.) -> results/tables/data_quality.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import date_to_sign, julian_to_gregorian

INTERIM = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "tables"

JULIAN = "Q1985786"
GREGORIAN = "Q1985727"
GENDER_MAP = {"Q6581097": "male", "Q6581072": "female"}


def dedupe_persons(df: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на человека; конфликтующие даты равного ранга -> исключение."""
    n0 = df["person"].nunique()
    pref = df[df["rank"] == "PreferredRank"]
    has_pref = set(pref["person"])
    rest = df[~df["person"].isin(has_pref)]
    df = pd.concat([pref, rest], ignore_index=True)
    # среди оставшихся: если у человека > 1 уникальной даты — выбросить
    ndates = df.groupby("person")["dob"].transform("nunique")
    df = df[ndates == 1].drop_duplicates(subset="person", keep="first")
    print(f"  dedupe: {n0} персон -> {df['person'].nunique()} "
          f"(исключено с конфликтующими датами: {n0 - df['person'].nunique()})")
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    parts = df["dob"].str.extract(r"^(\d{4})-(\d{2})-(\d{2})T").astype("Int64")
    df["year"], df["month"], df["day"] = parts[0], parts[1], parts[2]
    df = df.dropna(subset=["year", "month", "day"]).copy()
    for c in ("year", "month", "day"):
        df[c] = df[c].astype(int)

    julian_mask = df["calendar"] == JULIAN
    if julian_mask.any():
        conv = df.loc[julian_mask, ["year", "month", "day"]].apply(
            lambda r: julian_to_gregorian(r["year"], r["month"], r["day"]), axis=1
        )
        df.loc[julian_mask, ["year", "month", "day"]] = pd.DataFrame(
            conv.tolist(), index=conv.index, columns=["year", "month", "day"]
        )
    df["was_julian"] = julian_mask
    print(f"  юлианских дат конвертировано: {julian_mask.sum()}")
    return df


def quality_report(df: pd.DataFrame) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    n = len(df)
    rows = []
    for label, mask in [
        ("jan_1", (df.month == 1) & (df.day == 1)),
        ("jul_1", (df.month == 7) & (df.day == 1)),
        ("day_15_any_month", df.day == 15),
        ("dec_31", (df.month == 12) & (df.day == 31)),
    ]:
        expected = (12 / 365.25) if label == "day_15_any_month" else (1 / 365.25)
        share = mask.sum() / n
        rows.append({"pattern": label, "n": int(mask.sum()), "share": share,
                     "expected_share": expected, "excess_ratio": share / expected})
    rep = pd.DataFrame(rows)
    rep.to_csv(RESULTS / "data_quality.csv", index=False)
    print(rep.to_string(index=False))


def main() -> None:
    df = pd.read_parquet(INTERIM / "wikidata_all.parquet")
    print(f"загружено: {len(df)} строк")
    df = dedupe_persons(df)
    df = parse_dates(df)
    df = df[(df.year >= 1900) & (df.year <= 1990)]
    print(f"  после фильтра 1900-1990: {len(df)}")

    # страна рождения: первое P19 -> P17; иначе первое P27 (прокси)
    pc = pd.read_parquet(RAW / "place_country.parquet")
    place_to_country = (pc.drop_duplicates(subset="place", keep="first")
                        .set_index("place")["country"])
    first_pob = df["places_birth"].str.split("|").str[0].replace("", np.nan)
    first_cit = df["citizenships"].str.split("|").str[0].replace("", np.nan)
    df["birth_country"] = first_pob.map(place_to_country)
    proxy = df["birth_country"].isna() & first_cit.notna()
    df.loc[proxy, "birth_country"] = first_cit[proxy]
    df["country_source"] = np.select(
        [df["birth_country"].notna() & ~proxy, proxy],
        ["place_of_birth", "citizenship_proxy"], default="missing")
    print(df["country_source"].value_counts().to_string())

    df["gender"] = (df["genders"].str.split("|").str[0]
                    .map(GENDER_MAP).fillna("other_or_unknown"))
    df["sign"] = [date_to_sign(m, d) for m, d in zip(df["month"], df["day"])]
    df["born_jan1"] = (df.month == 1) & (df.day == 1)
    df["decade"] = (df.year // 10) * 10

    quality_report(df)

    out = df[["person", "name", "year", "month", "day", "decade", "sign",
              "was_julian", "born_jan1", "birth_country", "country_source",
              "gender", "sitelinks", "occupations"]]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED / "dataset.parquet", index=False)
    print(f"сохранено: {len(out)} записей -> {PROCESSED / 'dataset.parquet'}")


if __name__ == "__main__":
    main()
