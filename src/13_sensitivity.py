"""Сенситивити-анализы, обещанные PREREGISTRATION (§3.5, §4) и Amendment 2.

S1  jan1_included   — включены рождённые 1 января; ожидания БЕЗ условия на «не 1 января».
S2  p19_only        — только записи с настоящим местом рождения (country_source =
                      place_of_birth), без прокси по гражданству.
S3  single_category — H1 только на людях с одной категорией (исключение
                      мультикатегорийных, §4).
S4  no_julian_risk  — исключены страны×годы с риском немаркированных юлианских дат:
                      экс-СССР до 1918, Греция до 1923, Сербия до 1919, Болгария до 1916.
S5  control_var     — CI H2–H4 с учётом неопределённости сезонного контроля
                      (межгодовая дисперсия / n лет).

Во всех сценариях H2–H4 рядом с pooled-OR считается стратифицированный OR
(or_strat: биномиальная модель с offset logit p контроля, stats_lib.offset_logit_or).

Все строки получают эквивалентностный вердикт против SESOI (OR 1.10):
null_confirmed / effect / underpowered (см. stats_lib.equivalence_verdict).

Выход: results/tables/sensitivity.csv
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import control_sign_probs, control_sign_var, load_analysis_frame
from stats_lib import equivalence_verdict, observed_vs_expected, offset_logit_or

primary = importlib.import_module("05_analysis_primary")

GROUPS = [
    ("H2_Leo_actors", "h2_actor", "Leo"),
    ("H3_Aries_military", "h3_military", "Aries"),
    ("H3_Aries_athletes", "h3_sports", "Aries"),
    ("H4_Pisces_music_art", "h4_music_art", "Pisces"),
]

# Национальные переходы на григорианский календарь (год, с которого даты надёжны)
JULIAN_RISK = {
    **{c: 1918 for c in ("RUS UKR BLR ARM AZE GEO KAZ KGZ TJK TKM UZB MDA "
                         "LVA LTU EST").split()},
    "GRC": 1923, "SRB": 1919, "BGR": 1916,
}


def strata_for(df, mask, sign, exclude_jan1=True, with_var=False):
    strata = []
    g = df[mask & df["iso3"].notna()]
    for (iso3, decade), grp in g.groupby(["iso3", "decade"]):
        probs = control_sign_probs(iso3, int(decade), exclude_jan1)
        if probs is None:
            continue
        s = {"n": len(grp), "obs": int((grp["sign"] == sign).sum()),
             "p": float(probs[sign])}
        if with_var:
            v = control_sign_var(iso3, int(decade))
            if v is not None:
                s["var_p"] = float(v[sign])
        strata.append(s)
    return strata


def h1_row(scenario, df):
    r = primary.run_h1(df)
    return {"scenario": scenario, "hypothesis": "H1_sign_x_category_CMH",
            "n": r["n"], "p": r["p"], "effect": r["cramers_v_pooled"],
            "effect_type": "cramers_v", "n_strata": r["n_strata"]}


def group_rows(scenario, df, exclude_jan1=True, with_var=False):
    rows = []
    for name, flag, sign in GROUPS:
        strata = strata_for(df, df[flag], sign, exclude_jan1, with_var)
        if not strata:
            continue
        res = observed_vs_expected(strata)
        st = offset_logit_or(strata)
        rows.append({
            "scenario": scenario, "hypothesis": name, "n": res["n"], "p": res["p"],
            "effect": res["odds_ratio"], "effect_type": "or_pooled",
            "ci_lo": res["or_ci_lo"], "ci_hi": res["or_ci_hi"],
            "or_strat": st["or"], "or_strat_lo": st["or_lo"], "or_strat_hi": st["or_hi"],
            "n_strata": len(strata),
            "equivalence": equivalence_verdict(res["or_ci_lo"], res["or_ci_hi"]),
            "equivalence_strat": equivalence_verdict(st["or_lo"], st["or_hi"]),
        })
    return rows


def main() -> None:
    rows = []

    # S1: рождённые 1 января включены, ожидания безусловные
    df1 = load_analysis_frame(exclude_jan1=False)
    print(f"S1 jan1_included: n={len(df1)}")
    rows.append(h1_row("S1_jan1_included", df1))
    rows += group_rows("S1_jan1_included", df1, exclude_jan1=False)

    df = load_analysis_frame()

    # S2: только настоящий P19
    df2 = df[df["country_source"] == "place_of_birth"]
    print(f"S2 p19_only: n={len(df2)}")
    rows.append(h1_row("S2_p19_only", df2))
    rows += group_rows("S2_p19_only", df2)

    # S3: исключение мультикатегорийных (только H1 — группы H2-H4 флаговые)
    df3 = df[df["n_categories"] == 1]
    print(f"S3 single_category: n={len(df3)}")
    rows.append(h1_row("S3_single_category", df3))

    # S4: исключение юлиански-рисковых когорт
    risk = df["iso3"].map(JULIAN_RISK)
    df4 = df[risk.isna() | (df["year"] >= risk)]
    print(f"S4 no_julian_risk: n={len(df4)} (исключено {len(df) - len(df4)})")
    rows.append(h1_row("S4_no_julian_risk", df4))
    rows += group_rows("S4_no_julian_risk", df4)

    # S5: неопределённость контроля в CI (основная выборка)
    print("S5 control_var")
    rows += group_rows("S5_control_var", df, with_var=True)

    # Бейзлайн для сравнения: основная спецификация
    rows.append(h1_row("S0_baseline", df))
    rows += group_rows("S0_baseline", df)

    out = pd.DataFrame(rows)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "tables" / "sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
