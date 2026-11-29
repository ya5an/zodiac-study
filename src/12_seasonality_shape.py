"""Форма сезонности рождений: население (OWID) vs известные люди (Wikidata).

Приложение к расследованию аномалий (src/11): показывает, что весенний избыток
у образовательно-селективных профессий — усиление общевыборочного дифференциала
«элита vs население», а не свойство отдельных профессий.

1. Индекс среднесуточного темпа рождений по месяцам (100 = средний день года)
   для ключевых стран, ранние (1900-1920) и поздние (1960-1980) декады.
2. Помесячное O/E всей аналитической выборки Wikidata против сезонного контроля
   (страты iso3×декада, условно на «не рождён 1 января»).

Выходы: results/tables/seasonality_population_shape.csv,
        results/tables/wikidata_monthly_oe.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame
from stats_lib import month_probs_exclude_jan1

RESULTS = ROOT / "results" / "tables"

# среднесуточный темп: делим месячную долю на длину месяца (29 февраля с весом 0.2425)
DAYS = pd.Series([31, 28.2425, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
                 index=range(1, 13))

COUNTRIES = ["USA", "GBR", "FRA", "DEU", "CZE", "AUT", "ITA", "ESP", "SWE", "JPN", "RUS"]
ERAS = {"1900-1920": [1900, 1910, 1920], "1960-1980": [1960, 1970, 1980]}


def daily_index(seasonal: pd.DataFrame, iso3: str, decades: list[int]) -> pd.Series | None:
    sub = seasonal[(seasonal["iso3"] == iso3) & (seasonal["decade"].isin(decades))]
    m = sub.groupby("month")["share_of_year"].mean()
    if len(m) != 12:
        return None
    rate = m / DAYS
    return (rate / rate.mean() * 100).round(1)


def population_shape(seasonal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for era, decades in ERAS.items():
        for c in COUNTRIES:
            idx = daily_index(seasonal, c, decades)
            if idx is None:
                continue
            rows.append({"iso3": c, "era": era,
                         **{f"m{m:02d}": idx[m] for m in range(1, 13)},
                         "peak_month": int(idx.idxmax()), "trough_month": int(idx.idxmin())})
    return pd.DataFrame(rows)


def wikidata_monthly_oe(df: pd.DataFrame, seasonal: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["iso3"].notna()]
    obs, exp, var = np.zeros(13), np.zeros(13), np.zeros(13)
    for (iso3, decade), grp in sub.groupby(["iso3", "decade"]):
        c = seasonal[(seasonal["iso3"] == iso3) & (seasonal["decade"] == int(decade))]
        if len(c) != 12:
            continue
        mp = month_probs_exclude_jan1(c.set_index("month")["share_of_year"])
        n = len(grp)
        cnt = grp["month"].value_counts()
        for m in range(1, 13):
            obs[m] += int(cnt.get(m, 0))
            exp[m] += n * mp[m]
            var[m] += n * mp[m] * (1 - mp[m])
    rows = [{"month": m, "obs": int(obs[m]), "exp": round(exp[m], 1),
             "oe": round(obs[m] / exp[m], 4),
             "z": round((obs[m] - exp[m]) / np.sqrt(var[m]), 2)}
            for m in range(1, 13)]
    return pd.DataFrame(rows)


def main() -> None:
    seasonal = pd.read_parquet(ROOT / "data" / "processed" / "seasonal_births.parquet")

    shape = population_shape(seasonal)
    shape.to_csv(RESULTS / "seasonality_population_shape.csv", index=False)
    print("== население: индекс суточного темпа (100 = средний день) ==")
    print(shape.to_string(index=False))

    df = load_analysis_frame(columns=["decade", "month"])
    oe = wikidata_monthly_oe(df, seasonal)
    oe.to_csv(RESULTS / "wikidata_monthly_oe.csv", index=False)
    print(f"\n== O/E всей выборки Wikidata против населения (n={oe['obs'].sum()}) ==")
    print(oe.to_string(index=False))
    winter = oe[oe["month"].isin([12, 1])]
    spring = oe[oe["month"].isin([4, 5, 6])]
    print(f"зима(дек+янв) O/E={winter['obs'].sum() / winter['exp'].sum():.4f}; "
          f"весна(апр-июн) O/E={spring['obs'].sum() / spring['exp'].sum():.4f}")


if __name__ == "__main__":
    main()
