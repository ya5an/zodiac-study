"""Проверки ревью 2026-11-30: пересчитывает все числа, приведённые в REVIEW.md.

Запуск из корня репозитория:
    .venv/bin/python results/review_2026-11-30/review_probes.py
Выход: results/review_2026-11-30/review_probes.json
"""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "review_probes.json"
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame  # noqa: E402
from stats_lib import gcmh  # noqa: E402
from utils import SIGNS, date_to_sign  # noqa: E402

primary = importlib.import_module("05_analysis_primary")
triangulation = importlib.import_module("09_triangulation")

DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def shifted_zodiacs() -> dict:
    """GCMH H1 для настоящих границ знаков, календарных месяцев и зодиаков,
    сдвинутых на k = 1, 4, ..., 364 дня (29 февраля считается 28-м)."""
    df = load_analysis_frame(columns=["decade", "month", "day", "sign"])
    sub, cats = primary.h1_subset(
        df[["birth_country", "decade", "sign", "category_primary", "month", "day"]])
    group = sub.groupby(["birth_country", "decade"]).ngroup().to_numpy()
    cat = pd.Categorical(sub["category_primary"], categories=cats).codes
    n_strata, n_cats = group.max() + 1, len(cats)

    def stat(labels: np.ndarray) -> float:
        cell = (group * 12 + labels) * n_cats + cat
        tables = np.bincount(cell, minlength=n_strata * 12 * n_cats)
        return gcmh(tables.reshape(n_strata, 12, n_cats))["stat"]

    offset = np.concatenate([[0], np.cumsum(DAYS)])
    month = sub["month"].to_numpy()
    day = sub["day"].to_numpy().copy()
    day[(month == 2) & (day == 29)] = 28
    doy = offset[month - 1] + day - 1
    sign_of = np.array([SIGNS.index(date_to_sign(m, d))
                        for m in range(1, 13) for d in range(1, DAYS[m - 1] + 1)])
    real = stat(sign_of[doy])
    shifts = list(range(1, 365, 3))
    shifted = np.array([stat(sign_of[(doy + k) % 365]) for k in shifts])
    return {"n": int(len(sub)), "n_strata": int(n_strata), "df": 11 * (n_cats - 1),
            "real_zodiac_stat": round(real, 2), "calendar_month_stat": round(stat(month - 1), 2),
            "n_shifts": len(shifts), "shifted_median": round(float(np.median(shifted)), 2),
            "shifted_min": round(float(shifted.min()), 2),
            "shifted_max": round(float(shifted.max()), 2),
            "share_shifted_ge_real": round(float((shifted >= real).mean()), 3)}


def v_at_sesoi(df: pd.DataFrame) -> dict:
    """V Крамера, если в каждой категории (>= 5000 человек) свой знак имеет
    данный OR, остальные знаки равновероятны."""
    shares = df["category_primary"].value_counts()
    shares = shares[shares >= 5000]
    shares = (shares / shares.sum()).to_numpy()

    def v_of(odds_ratio: float) -> float:
        table = np.zeros((12, len(shares)))
        for j, w in enumerate(shares):
            odds = np.ones(12)
            odds[j % 12] = odds_ratio
            table[:, j] = w * odds / odds.sum()
        r, c = table.sum(1, keepdims=True), table.sum(0, keepdims=True)
        phi2 = ((table - r * c) ** 2 / (r * c)).sum()
        return float(np.sqrt(phi2 / (min(table.shape) - 1)))

    return {"n_categories": len(shares), "v_at_or_1_10": round(v_of(1.10), 4),
            "v_at_or_1_25": round(v_of(1.25), 4), "v_at_or_1_50": round(v_of(1.50), 4),
            "or_for_v_0_05": round(optimize.brentq(lambda o: v_of(o) - 0.05, 1.0, 50.0), 3)}


def spotcheck_intervals() -> dict:
    def cp(k, n):
        return [round(float(stats.beta.ppf(0.025, k, n - k + 1)), 4),
                round(float(stats.beta.ppf(0.975, k + 1, n - k)), 4)]
    verdicts = pd.read_csv(ROOT / "results/tables/julian_spotcheck.csv")["verdict"]
    return {"current_counts": verdicts.value_counts().to_dict(),
            "v1_8_initial_2_of_37_ci95": cp(2, 37),
            "current_3_of_69_ci95": cp(3, 69),
            "chi2_q05_df55": round(float(stats.chi2.ppf(0.05, 55)), 2)}


def everypolitician_mapping() -> dict:
    ep = pd.read_parquet(ROOT / "data/raw/everypolitician_persons.parquet")
    ep = ep[ep["birth_date"].str[:4].astype(int).between(1900, 1990)]
    unmapped = ep.loc[~ep["country"].isin(triangulation.NAME_TO_ISO3), "country"].value_counts()
    seasonal = pd.read_parquet(ROOT / "data/processed/seasonal_births.parquet")
    usa = seasonal[seasonal["iso3"] == "USA"]["decade"]
    return {"persons_1900_1990": int(len(ep)),
            "united_states_of_america_unmapped": int(unmapped.get("United States of America", 0)),
            "usa_seasonal_decades": [int(usa.min()), int(usa.max())],
            "top_unmapped": unmapped.head(10).to_dict()}


def calendar_and_heaping() -> dict:
    df = pd.read_parquet(ROOT / "data/processed/dataset_categorized.parquet",
                         columns=["year", "month", "day", "was_julian", "born_jan1",
                                  "birth_country", "category_primary"])
    a = df[df["category_primary"].notna() & ~df["born_jan1"]]
    iso = a["birth_country"].map(
        pd.read_parquet(ROOT / "data/reference/country_iso3.parquet").set_index("country")["iso3"])
    missing_risk = {f"{c}<{y}": int(((iso == c) & (a["year"] < y)).sum())
                    for c, y in [("ROU", 1919), ("MNE", 1919), ("MKD", 1919), ("TUR", 1917)]}
    julian = a[a["was_julian"]]

    def first_day_excess(frame: pd.DataFrame) -> float:
        counts = frame[(frame["day"] <= 28) & (frame["month"] > 1)]["day"].value_counts()
        return round(float(counts[1] / counts.drop(1).mean()), 3)

    by_month = {}
    for m in range(2, 13):
        counts = a[(a["month"] == m) & (a["day"] <= 28)]["day"].value_counts()
        by_month[m] = round(float(counts[1] / counts.drop(1).mean()), 3)
    counts = a[(a["day"] <= 28) & (a["month"] > 1)]["day"].value_counts()
    return {"analysis_n": int(len(a)),
            "missing_calendar_risk_cohorts": missing_risk,
            "was_julian_in_analysis": int(len(julian)),
            "was_julian_born_1918_or_later": int((julian["year"] >= 1918).sum()),
            "day1_excess_feb_dec": first_day_excess(a),
            "day15_excess_feb_dec": round(float(counts[15] / counts.drop([1, 15]).mean()), 3),
            "day1_excess_by_month": by_month,
            "day1_excess_by_decade": {int(d): first_day_excess(g)
                                      for d, g in a.groupby((a["year"] // 10) * 10)},
            "share_without_country": round(float(a["birth_country"].isna().mean()), 4)}


def taxonomy_by_source() -> dict:
    t = pd.read_csv(ROOT / "results/tables/taxonomy_validation.csv")
    return {source: {"domain": g["domain_verdict"].value_counts().to_dict(),
                     "occupation": g["occ_verdict"].value_counts().to_dict()}
            for source, g in t.groupby("review_source")}


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    frame = load_analysis_frame(columns=["decade"])
    result = {"commit": commit,
              "shifted_zodiacs_h1": shifted_zodiacs(),
              "v_at_sesoi": v_at_sesoi(frame),
              "spotcheck": spotcheck_intervals(),
              "everypolitician": everypolitician_mapping(),
              "calendar_and_heaping": calendar_and_heaping(),
              "taxonomy_by_source": taxonomy_by_source()}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
