"""Триангуляция на источниках, независимых от Wikidata (PREREGISTRATION §9).

Источники:
1. Transfermarkt (HF ngeorgea/transfermarkt-player-scores, снимок 2026-11-29) —
   собственная база Transfermarkt, полностью независима от Wikidata. Футболисты
   с полными датами и страной рождения. Проверяем: RAE Англия/Япония, «эффект Овна».
2. Nobel Prize API — независимый источник. Тест независимости знак × категория премии.
3. EveryPolitician (архив 2019) — ЧАСТИЧНО независим (даты собирались из парламентских
   источников И Wikidata) — используется как вторичная проверка для политиков.
   Единица наблюдения — человек (country, person_id), см. src/00_fetch_external.py.

Сравнение с соответствующими Wikidata-результатами — в results/tables/triangulation.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import control_sign_probs
from stats_lib import observed_vs_expected
from utils import date_to_sign

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results" / "tables"

# страна Transfermarkt/EveryPolitician -> iso3 сезонного контроля
NAME_TO_ISO3 = {
    "England": "GBR", "Scotland": "GBR", "Wales": "GBR", "Northern Ireland": "GBR",
    "United Kingdom": "GBR", "Japan": "JPN", "Canada": "CAN", "France": "FRA",
    "Spain": "ESP", "Italy": "ITA", "Germany": "DEU", "Netherlands": "NLD",
    "Portugal": "PRT", "Austria": "AUT", "Belgium": "BEL", "Switzerland": "CHE",
    "Sweden": "SWE", "Norway": "NOR", "Denmark": "DNK", "Finland": "FIN",
    "Poland": "POL", "Czech Republic": "CZE", "Czechia": "CZE", "Slovakia": "SVK",
    "Hungary": "HUN", "Greece": "GRC", "Bulgaria": "BGR", "Croatia": "HRV",
    "Slovenia": "SVN", "Estonia": "EST", "Latvia": "LVA", "Lithuania": "LTU",
    "Russia": "RUS", "Ukraine": "UKR", "Belarus": "BLR", "Ireland": "IRL",
    "Iceland": "ISL", "Luxembourg": "LUX", "United States of America": "USA", "United States": "USA", "USA": "USA",
    "Australia": "AUS", "New Zealand": "NZL", "Chile": "CHL", "Israel": "ISR",
    "South Korea": "KOR", "Korea, South": "KOR", "Taiwan": "TWN", "Hong Kong": "HKG",
}


def month_share_probs(iso3: str, decade: int, months: list[int]) -> float | None:
    """Ожидаемая доля рождений в заданных месяцах из сезонного контроля
    (условно на «не рождён 1 января» — выборки исключают 1 января)."""
    from analysis_prep import _seasonal
    from stats_lib import month_probs_exclude_jan1
    s = _seasonal()
    sub = s[(s["iso3"] == iso3) & (s["decade"] == decade)]
    if len(sub) != 12:
        return None
    shares = month_probs_exclude_jan1(sub.set_index("month")["share_of_year"])
    return float(shares[shares.index.isin(months)].sum())


def rae_quarter_test(df: pd.DataFrame, iso3: str, cutoff: int) -> dict:
    """Избыток рождений в 3 месяца после отсечки, стратифицированно по декадам."""
    months = [(cutoff - 1 + i) % 12 + 1 for i in range(3)]
    obs, exp, tot = 0, 0.0, 0
    for decade, grp in df.groupby("decade"):
        p = month_share_probs(iso3, int(decade), months)
        if p is None:
            continue
        tot += len(grp)
        obs += int(grp["month"].isin(months).sum())
        exp += len(grp) * p
    if tot < 100:
        return {"n": tot, "note": "мало данных"}
    se = np.sqrt(exp * (1 - exp / tot))
    return {"n": tot, "obs": obs, "exp": round(exp, 1),
            "excess_pct": round(100 * (obs - exp) / exp, 2),
            "z": round(float((obs - exp) / se), 2)}


def sign_test(df: pd.DataFrame, target_sign: str) -> dict:
    """Наблюдаемое vs ожидаемое число знака, страты iso3×decade с контролем."""
    strata = []
    for (iso3, decade), grp in df.groupby(["iso3", "decade"]):
        probs = control_sign_probs(iso3, int(decade))
        if probs is None:
            continue
        strata.append({"n": len(grp), "obs": int((grp["sign"] == target_sign).sum()),
                       "p": float(probs[target_sign])})
    return observed_vs_expected(strata) if strata else {}


def load_transfermarkt() -> pd.DataFrame:
    p = pd.read_csv(RAW / "transfermarkt_players.csv",
                    usecols=["country_of_birth", "date_of_birth"])
    p["date_of_birth"] = pd.to_datetime(p["date_of_birth"], errors="coerce")
    p = p.dropna()
    p["year"] = p["date_of_birth"].dt.year
    p["month"] = p["date_of_birth"].dt.month
    p["day"] = p["date_of_birth"].dt.day
    p["decade"] = (p["year"] // 10) * 10
    p["sign"] = [date_to_sign(m, d) for m, d in zip(p["month"], p["day"])]
    p["iso3"] = p["country_of_birth"].map(NAME_TO_ISO3)
    # исключаем 1 января по тому же правилу, что и в основном анализе
    p = p[~((p["month"] == 1) & (p["day"] == 1))]
    return p


def upper_cramers_v(chi2: float, dof: int, n: int, k: int) -> float:
    """Односторонняя 95%-я граница по нецентральному χ² на области V ∈ [0, 1]."""
    def residual(v):
        return stats.ncx2.cdf(chi2, dof, n * k * v**2) - 0.05

    if residual(0) <= 0:
        return 0.0
    if residual(1) >= 0:
        return 1.0
    return optimize.brentq(residual, 0, 1)


def nobel_independence() -> dict:
    d = json.load(open(RAW / "nobel_laureates.json"))
    rows = []
    for l in d.get("laureates", []):
        bd = l.get("birth", {}).get("date", "")
        if not bd or "-00" in bd:
            continue
        y, m, dd = map(int, bd.split("-"))
        if m == 1 and dd == 1:
            continue
        for prize in l.get("nobelPrizes", []):
            cat = prize.get("category", {}).get("en")
            if cat:
                rows.append({"sign": date_to_sign(m, dd), "category": cat})
                break
    df = pd.DataFrame(rows)
    tab = pd.crosstab(df["sign"], df["category"])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    # Незначимость ≠ эквивалентность: приближённая верхняя 95%-граница V по
    # нецентральному χ² (λ = n·k·V²) и мощность при V = SESOI 0.05
    n, k = len(df), min(tab.shape) - 1
    lam = lambda v: n * k * v * v
    v_hi = upper_cramers_v(chi2, dof, n, k)
    power = stats.ncx2.sf(stats.chi2.ppf(0.95, dof), dof, lam(0.05))
    return {"n": n, "chi2": round(chi2, 2), "df": dof, "p": round(p, 4),
            # сырое V при df=55 и n≈1000 смещено вверх (E χ² = df уже при нуле)
            "cramers_v_bias_corr": round(float(np.sqrt(max(0.0, chi2 - dof) / (n * k))), 4),
            "v_upper95": round(float(v_hi), 4), "power_at_v05": round(float(power), 3)}


def load_everypolitician() -> pd.DataFrame:
    """Одна строка на человека (country, person_id); собирается src/00_fetch_external.py."""
    df = pd.read_parquet(RAW / "everypolitician_persons.parquet")
    if "person_id" not in df.columns:
        raise RuntimeError("устаревший кеш EveryPolitician без person_id: "
                           "перезапустите src/00_fetch_external.py --force")
    assert not df.duplicated(["country", "person_id"]).any()
    return df


def main() -> None:
    out = []

    tm = load_transfermarkt()
    print(f"Transfermarkt: {len(tm)} игроков (искл. 1 января)")
    for label, iso3, cutoff, mask in [
        ("TM_soccer_England_RAE", "GBR", 9, tm["country_of_birth"] == "England"),
        ("TM_soccer_Japan_RAE", "JPN", 4, tm["country_of_birth"] == "Japan"),
    ]:
        r = rae_quarter_test(tm[mask], iso3, cutoff)
        out.append({"test": label, **r})
        print(label, r)

    aries = sign_test(tm[tm["iso3"].notna()], "Aries")
    out.append({"test": "TM_soccer_Aries", "n": aries.get("n"),
                "obs": aries.get("obs"), "exp": round(aries.get("exp", 0), 1),
                "z": round(aries.get("z", np.nan), 2), "p": aries.get("p"),
                "odds_ratio": round(aries.get("odds_ratio", np.nan), 4)})
    print("TM_soccer_Aries", aries)

    nb = nobel_independence()
    out.append({"test": "Nobel_sign_x_category", **nb})
    print("Nobel", nb)

    ep = load_everypolitician()
    parts = ep["birth_date"].str.split("-", expand=True).astype(int)
    ep["year"], ep["month"], ep["day"] = parts[0], parts[1], parts[2]
    ep = ep[(ep["year"] >= 1900) & (ep["year"] <= 1990)]
    ep = ep[~((ep["month"] == 1) & (ep["day"] == 1))]
    ep["decade"] = (ep["year"] // 10) * 10
    ep["sign"] = [date_to_sign(m, d) for m, d in zip(ep["month"], ep["day"])]
    ep["iso3"] = ep["country"].map(NAME_TO_ISO3)
    epc = ep[ep["iso3"].notna()]
    print(f"EveryPolitician: {len(ep)} политиков 1900-1990 с полной датой, "
          f"{len(epc)} со страной с контролем")
    for sign in ("Aries", "Leo", "Pisces"):
        r = sign_test(epc, sign)
        out.append({"test": f"EP_politicians_{sign}", "n": r.get("n"),
                    "obs": r.get("obs"), "exp": round(r.get("exp", 0), 1),
                    "z": round(r.get("z", np.nan), 2), "p": r.get("p"),
                    "odds_ratio": round(r.get("odds_ratio", np.nan), 4)})
        print(f"EP_{sign}", r)

    pd.DataFrame(out).to_csv(RESULTS / "triangulation.csv", index=False)
    print("сохранено:", RESULTS / "triangulation.csv")


if __name__ == "__main__":
    main()
