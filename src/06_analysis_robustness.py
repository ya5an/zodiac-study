"""Устойчивость H1 (PREREGISTRATION §9) + H-RAE (позитивный контроль).

Подвыборки: континент, эпоха, пол, известность (топ-10% sitelinks).
H-RAE: избыток рождений в первом квартале после национальной даты отсечки
у футболистов (Англия: сентябрь; Япония: апрель) и хоккеистов (Канада: январь).

Выход: results/tables/robustness.csv, results/tables/h_rae.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import country_continent_map, load_analysis_frame, resolve_country

import importlib

primary = importlib.import_module("05_analysis_primary")

CONTINENT_NAMES = {"Q46": "Europe", "Q48": "Asia", "Q49": "North America",
                   "Q18": "South America", "Q15": "Africa", "Q538": "Oceania",
                   "Q55643": "Oceania"}

RAE_SPECS = [  # (имя, флаг, iso3, месяц отсечки)
    ("soccer_England", "rae_soccer", "GBR", 9),
    ("soccer_Japan", "rae_soccer", "JPN", 4),  # отсечка 2 апреля; квартал — по целым месяцам
    ("hockey_Canada", "rae_hockey", "CAN", 1),
]


def run_robustness(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["birth_country", "decade", "year", "country_source", "sign",
             "category_primary", "sitelinks", "gender"]].copy()
    df["continent"] = resolve_country(df, country_continent_map()).map(CONTINENT_NAMES)
    thr = df["sitelinks"].quantile(0.9)

    subsets = {
        "all": slice(None),
        **{f"continent_{v}": df["continent"] == v
           for v in sorted(df["continent"].dropna().unique())},
        "era_1900_1929": df["year"].between(1900, 1929),
        "era_1930_1959": df["year"].between(1930, 1959),
        "era_1960_1989": df["year"].between(1960, 1989),
        "gender_male": df["gender"] == "male",
        "gender_female": df["gender"] == "female",
        "top10pct_sitelinks": df["sitelinks"] >= thr,
        "bottom90pct_sitelinks": df["sitelinks"] < thr,
    }
    rows = []
    for name, mask in subsets.items():
        sub = df.loc[mask, ["birth_country", "decade", "sign", "category_primary"]]
        if len(sub) < 20000:
            continue
        r = primary.run_h1(sub)
        rows.append({"subset": name, **{k: r[k] for k in
                     ("stat", "df", "p", "n", "n_strata", "cramers_v_pooled")}})
        print(rows[-1])
    return pd.DataFrame(rows)


def month_probs(iso3: str, decade: int) -> pd.Series | None:
    """Месячные доли рождений из контроля, условные на «не рождён 1 января»."""
    from analysis_prep import _seasonal
    from stats_lib import month_probs_exclude_jan1
    s = _seasonal()
    sub = s[(s["iso3"] == iso3) & (s["decade"] == decade)]
    if len(sub) != 12:
        return None
    return month_probs_exclude_jan1(sub.set_index("month")["share_of_year"])


def run_rae(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, flag, iso3, cutoff in RAE_SPECS:
        g = df[df[flag] & (df["iso3"] == iso3)]
        q_months = [(cutoff - 1 + i) % 12 + 1 for i in range(3)]
        obs_n, exp_n, tot = 0, 0.0, 0
        for decade, grp in g.groupby("decade"):
            mp = month_probs(iso3, int(decade))
            if mp is None:
                continue
            tot += len(grp)
            obs_n += int(grp["month"].isin(q_months).sum())
            exp_n += len(grp) * mp[q_months].sum()
        if tot < 200:
            rows.append({"group": name, "n": tot, "note": "слишком мало данных"})
            continue
        p_exp = exp_n / tot
        se = np.sqrt(tot * p_exp * (1 - p_exp))
        z = (obs_n - exp_n) / se
        rows.append({"group": name, "iso3": iso3, "cutoff_month": cutoff, "n": tot,
                     "obs_q1_after_cutoff": obs_n, "exp_q1_after_cutoff": round(exp_n, 1),
                     "excess_pct": round(100 * (obs_n - exp_n) / exp_n, 2),
                     "z": round(float(z), 2)})
        print(rows[-1])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_analysis_frame(columns=["decade", "year", "month", "sign", "sitelinks", "gender"])
    run_robustness(df).to_csv(ROOT / "results" / "tables" / "robustness.csv", index=False)
    run_rae(df).to_csv(ROOT / "results" / "tables" / "h_rae.csv", index=False)
