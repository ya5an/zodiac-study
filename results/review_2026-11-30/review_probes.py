"""Проверки ревью 2026-11-30: пересчитывает диагностические показатели для текущей версии кода.

Запуск из корня репозитория:
    .venv/bin/python results/review_2026-11-30/review_probes.py
Выход: results/review_2026-11-30/review_probes.json
"""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "review_probes.json"
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame  # noqa: E402

triangulation = importlib.import_module("09_triangulation")

calendar_checks = importlib.import_module("19_calendar_diagnostics")


def spotcheck_intervals() -> dict:
    def cp(k, n):
        return [round(float(stats.beta.ppf(0.025, k, n - k + 1)), 4),
                round(float(stats.beta.ppf(0.975, k + 1, n - k)), 4)]
    verdicts = pd.read_csv(ROOT / "results/tables/julian_spotcheck.csv")["verdict"]
    resolved = verdicts.isin(["ok", "mismatch", "julian_suspect"])
    errors = verdicts.isin(["mismatch", "julian_suspect"])
    return {"current_counts": verdicts.value_counts().to_dict(),
            "v1_8_initial_2_of_37_ci95": cp(2, 37),
            "current_ci95": cp(errors.sum(), resolved.sum()),
            "chi2_q05_df55": round(float(stats.chi2.ppf(0.05, 55)), 2)}


def everypolitician_mapping() -> dict:
    ep = pd.read_parquet(ROOT / "data/raw/everypolitician_persons.parquet")
    ep = ep[ep["birth_date"].str[:4].astype(int).between(1900, 1990)]
    unmapped = ep.loc[~ep["country"].isin(triangulation.NAME_TO_ISO3), "country"].value_counts()
    seasonal = pd.read_parquet(ROOT / "data/processed/seasonal_births.parquet")
    usa = seasonal[seasonal["iso3"] == "USA"]["decade"]
    us_dates = ep.loc[ep.country.eq("United States of America"), "birth_date"]
    us_decades = us_dates.str[:4].astype(int) // 10 * 10
    covered_decades = usa.value_counts().loc[lambda counts: counts == 12].index
    eligible = ~us_dates.str.endswith("-01-01") & us_decades.isin(covered_decades)
    return {"usa_before_filters": len(us_dates), "usa_eligible": int(eligible.sum()),
            "persons_1900_1990": int(len(ep)),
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
    frame = load_analysis_frame(columns=["decade", "month", "day", "sign"])
    result = {"base_commit": commit,
              "shifted_zodiacs_h1": calendar_checks.shifted_zodiacs(frame),
              "v_at_sesoi": calendar_checks.v_at_sesoi(frame),
              "spotcheck": spotcheck_intervals(),
              "everypolitician": everypolitician_mapping(),
              "calendar_and_heaping": calendar_and_heaping(),
              "taxonomy_by_source": taxonomy_by_source()}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
