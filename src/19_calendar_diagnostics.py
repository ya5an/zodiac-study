"""Разведочные проверки после ревью v1.8 (поправка 9)."""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

from analysis_prep import MIN_CATEGORY, julian_risk_mask, load_analysis_frame
from stats_lib import gcmh
from utils import SIGNS, date_to_sign

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
primary = importlib.import_module("05_analysis_primary")
sensitivity = importlib.import_module("13_sensitivity")

DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def shifted_zodiacs(df: pd.DataFrame) -> dict:
    """GCMH H1 для настоящих границ знаков, календарных месяцев и зодиаков,
    сдвинутых на k = 1, 4, ..., 364 дня (29 февраля считается 28-м)."""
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
    вес √OR, остальные знаки равновероятны. Максимальный контраст S6 равен OR."""
    shares = df["category_primary"].value_counts()
    shares = shares[shares >= MIN_CATEGORY]
    shares = (shares / shares.sum()).to_numpy()

    def v_of(odds_ratio: float) -> float:
        table = np.zeros((12, len(shares)))
        for j, w in enumerate(shares):
            odds = np.ones(12)
            odds[j % 12] = np.sqrt(odds_ratio)
            table[:, j] = w * odds / odds.sum()
        r, c = table.sum(1, keepdims=True), table.sum(0, keepdims=True)
        phi2 = ((table - r * c) ** 2 / (r * c)).sum()
        return float(np.sqrt(phi2 / (min(table.shape) - 1)))

    return {"n_categories": len(shares), "v_at_or_1_10": round(v_of(1.10), 4),
            "v_at_or_1_25": round(v_of(1.25), 4), "v_at_or_1_50": round(v_of(1.50), 4),
            "or_for_v_0_05": round(optimize.brentq(lambda o: v_of(o) - 0.05, 1.0, 50.0), 3)}


def main() -> None:
    df = load_analysis_frame(columns=["decade", "month", "day", "year", "sign", "was_julian"])
    diagnostics = {"shifted_zodiacs_h1": shifted_zodiacs(df), "v_at_sesoi": v_at_sesoi(df)}
    counts = df.loc[df.month.gt(1) & df.day.le(28), "day"].value_counts()
    diagnostics["date_quality"] = {
        "first_day_ratio": counts[1] / counts.drop(1).mean(),
        "fifteenth_day_ratio": counts[15] / counts.drop([1, 15]).mean(),
        "julian_label_from_1918": int((df.was_julian & df.year.ge(1918)).sum()),
    }
    # Расширение S4 после просмотра данных. Границы — прокси по стране и году.
    extra_cutoff = df.iso3.map({"ROU": 1919, "MNE": 1919, "MKD": 1919, "TUR": 1917})
    extra_cutoff = extra_cutoff.mask(df.birth_country.eq("Q12560"), 1917)  # Османская империя
    baseline_risk = julian_risk_mask(df)
    additional = df.year.lt(extra_cutoff) & ~baseline_risk
    diagnostics["extra_calendar_exclusions"] = int(additional.sum())
    extended = df.loc[~(baseline_risk | additional)]
    rows = [sensitivity.h1_row("extended_calendar", extended)]
    rows.extend(sensitivity.group_rows("extended_calendar", extended))
    filtered = df.loc[~df.day.isin([1, 15])]
    rows.append(sensitivity.h1_row("exclude_days_1_15", filtered))
    rows.extend(sensitivity.group_rows("exclude_days_1_15", filtered, excluded_days=(1, 15)))
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "calendar_sensitivity.csv", index=False)
    (TABLES / "calendar_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


if __name__ == "__main__":
    main()
