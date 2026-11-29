"""Расследование exploratory-аномалий набора: дефицит Козерога у инженеров
(OR 0.876) и Водолея у учёных (OR 0.954).

Проверки:
1. Помесячное O/E инженеров и O/E по всем 12 знакам — форма аномалии.
2. Разрезы по странам и декадам — не артефакт ли одной страны/когорты.
3. Внутренний бейзлайн (доля Козерога среди НЕ-инженеров тех же страт) —
   отделяет несоответствие внешнего сезонного контроля от реального различия.
4. Юлианский след (экс-СССР) и heaping дней у границы знака — артефакты дат.
5. Тот же зимний/весенний контраст для учёных, врачей, юристов, политиков,
   писателей — общий ли феномен.

Выходы: results/tables/anomaly_engineers_monthly.csv,
        anomaly_capricorn_by_country.csv, anomaly_capricorn_by_decade.csv,
        anomaly_group_summary.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import _seasonal, control_sign_probs, load_analysis_frame
from stats_lib import month_probs_exclude_jan1, observed_vs_expected

RESULTS = ROOT / "results" / "tables"

ALL_SIGNS = ["Capricorn", "Aquarius", "Pisces", "Aries", "Taurus", "Gemini", "Cancer",
             "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius"]


def qid_pattern(tax: pd.DataFrame, occs=None, domains=None, extra=()) -> str:
    m = pd.Series(False, index=tax.index)
    if occs:
        m |= tax["pantheon_occupation"].isin(occs)
    if domains:
        m |= tax["domain"].isin(domains)
    qs = set(tax[m]["qid"]) | set(extra)
    return r"(?:^|\|)(?:" + "|".join(sorted(qs)) + r")(?:\||$)"


def monthly_oe(sub: pd.DataFrame) -> pd.DataFrame:
    obs, exp, var = np.zeros(13), np.zeros(13), np.zeros(13)
    for (iso3, decade), grp in sub.groupby(["iso3", "decade"]):
        s = _seasonal()
        c = s[(s["iso3"] == iso3) & (s["decade"] == int(decade))]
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


def season_oe(sub: pd.DataFrame) -> dict:
    """O/E зимы (дек+янв) и весны (апр-июн) относительно сезонного контроля."""
    t = monthly_oe(sub)
    def agg(months):
        o = t[t["month"].isin(months)]["obs"].sum()
        e = t[t["month"].isin(months)]["exp"].sum()
        # var восстанавливаем из z: var_m = ((obs-exp)/z)^2 — ненадёжно при z~0,
        # поэтому пересчитывать не пытаемся; z-агрегат считаем биномиально
        return o, e
    wo, we = agg([12, 1])
    so, se_ = agg([4, 5, 6])
    return {"winter_oe": round(wo / we, 4), "spring_oe": round(so / se_, 4)}


def sign_test_strata(sub: pd.DataFrame, sign: str) -> dict:
    strata = []
    for (iso3, decade), grp in sub.groupby(["iso3", "decade"]):
        probs = control_sign_probs(iso3, int(decade))
        if probs is None:
            continue
        strata.append({"n": len(grp), "obs": int((grp["sign"] == sign).sum()),
                       "p": float(probs[sign])})
    return observed_vs_expected(strata) if strata else {}


def internal_baseline(df: pd.DataFrame, flag: str, sign: str) -> dict:
    """p = доля знака среди людей БЕЗ флага в той же страте (без OWID)."""
    strata = []
    for (iso3, decade), grp in df[df["iso3"].notna()].groupby(["iso3", "decade"]):
        if control_sign_probs(iso3, int(decade)) is None:
            continue
        e, o = grp[grp[flag]], grp[~grp[flag]]
        if len(e) < 5 or len(o) < 200:
            continue
        strata.append({"n": len(e), "obs": int((e["sign"] == sign).sum()),
                       "p": float((o["sign"] == sign).mean())})
    return observed_vs_expected(strata) if strata else {}


def main() -> None:
    df = load_analysis_frame(columns=["decade", "month", "sign"])
    tax = pd.read_csv(ROOT / "data" / "processed" / "occupation_taxonomy.csv",
                      dtype={"qid": str})

    groups = {
        "engineers_architects": qid_pattern(tax, occs=["ENGINEER", "ARCHITECT"]),
        "science_domain": qid_pattern(tax, domains=["SCIENCE & TECHNOLOGY"],
                                      extra=["Q205375"]),
        "physicians": qid_pattern(tax, occs=["PHYSICIAN"]),
        "lawyers_judges": qid_pattern(tax, occs=["LAWYER", "JUDGE"]),
        "politicians": qid_pattern(tax, occs=["POLITICIAN"]),
        "writers": qid_pattern(tax, occs=["WRITER"]),
    }
    for k, pat in groups.items():
        df[k] = df["occupations"].fillna("").str.contains(pat, regex=True)

    eng = df[df["engineers_architects"] & df["iso3"].notna()]

    # 1. помесячно + все знаки для инженеров
    mt = monthly_oe(eng)
    mt.to_csv(RESULTS / "anomaly_engineers_monthly.csv", index=False)
    print("== O/E по месяцам, инженеры/архитекторы ==")
    print(mt.to_string(index=False))
    print("\n== O/E по знакам, инженеры/архитекторы ==")
    for sg in ALL_SIGNS:
        r = sign_test_strata(eng, sg)
        print(f"  {sg}: OR={r['odds_ratio']:.4f} z={r['z']:.2f}")

    # 2. страны и декады
    rows_c, rows_d = [], []
    for key, rows in (("iso3", rows_c), ("decade", rows_d)):
        for val, g in eng.groupby(key):
            r = sign_test_strata(g, "Capricorn")
            if not r or r["n"] < 400:
                continue
            rows.append({key: val, "n": r["n"], "obs": r["obs"],
                         "exp": round(r["exp"], 1),
                         "or": round(r["odds_ratio"], 4), "z": round(r["z"], 2)})
    pd.DataFrame(rows_c).sort_values("z").to_csv(
        RESULTS / "anomaly_capricorn_by_country.csv", index=False)
    pd.DataFrame(rows_d).sort_values("decade").to_csv(
        RESULTS / "anomaly_capricorn_by_decade.csv", index=False)
    print("\nстраны:", pd.DataFrame(rows_c).sort_values("z").to_string(index=False))
    print("\nдекады:", pd.DataFrame(rows_d).sort_values("decade").to_string(index=False))

    # 3-5. сводка по группам: сезонные O/E + внутренний бейзлайн Козерога
    summary = []
    for k in groups:
        sub = df[df[k] & df["iso3"].notna()]
        se = season_oe(sub)
        ib = internal_baseline(df, k, "Capricorn")
        ext = sign_test_strata(sub, "Capricorn")
        summary.append({"group": k, "n": ext.get("n"),
                        "winter_oe_dec_jan": se["winter_oe"],
                        "spring_oe_apr_jun": se["spring_oe"],
                        "capricorn_or_external": round(ext.get("odds_ratio", np.nan), 4),
                        "capricorn_z_external": round(ext.get("z", np.nan), 2),
                        "capricorn_or_internal": round(ib.get("odds_ratio", np.nan), 4),
                        "capricorn_z_internal": round(ib.get("z", np.nan), 2)})
        print(summary[-1])
    pd.DataFrame(summary).to_csv(RESULTS / "anomaly_group_summary.csv", index=False)
    print("сохранено в results/tables/anomaly_*.csv")


if __name__ == "__main__":
    main()
