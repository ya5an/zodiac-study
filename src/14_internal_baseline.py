"""Внутренний бейзлайн (Amendment 2): целевая профессия против остальных людей
Wikidata тех же страт страна×декада — 2×2 Mantel-Haenszel.

Мотивация: внешний популяционный контроль сезонности систематически смещён
относительно выборки Wikidata (весенний избыток «известных», см.
src/12_seasonality_shape.py) — внутренний бейзлайн от этого смещения свободен
и покрывает 100% страт (не требует внешнего контроля). Применяется к H2-H4
и всем testable-парам exploratory-набора.

Дополнительно: RAE-декомпозиция H3b — избыток Овна у спортсменов отдельно для
стран с отсечкой 1 января и для GBR (1 сентября) / JPN (2 апреля). Если избыток
концентрируется в январских странах, заявление «H3b объясняется RAE» получает
расчётное подтверждение.

Япония по дням (разведочно, добавлено 2026-12-28 после просмотра результатов):
учебный год начинается 1 апреля, но возрастная группа — это родившиеся со 2 апреля
по 1 апреля следующего года, поэтому отсечка проходит внутри Овна.
Спортсмены и остальные люди из Wikidata сравниваются с ожиданием по месячной
рождаемости до и после отсечки.

Разложение для H2–H4 и Козерог→инженеры: внешний контроль против внутреннего
бейзлайна на тех же покрытых стратах и отдельно на непокрытых
(matched_decomposition).

Выход: results/tables/internal_baseline.csv, results/tables/rae_decomposition.csv,
       results/tables/internal_vs_external_matched.csv,
       results/tables/rae_japan_periods.csv, results/tables/rae_japan_daily.csv,
       results/figures/H3_Aries_athletes_by_country.png,
       results/figures/H3_Japan_athletes_daily.png
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import control_day_probs, control_sign_probs, load_analysis_frame
from figures import plot_japan_daily, plot_odds_ratios, sample_note
from stats_lib import bh_fdr, equivalence_verdict, observed_vs_expected, offset_logit_or

battery_mod = importlib.import_module("10_exploratory_battery")

PRIMARY_GROUPS = [
    ("H2_Leo_actors", "h2_actor", "Leo"),
    ("H3_Aries_military", "h3_military", "Aries"),
    ("H3_Aries_athletes", "h3_sports", "Aries"),
    ("H4_Pisces_music_art", "h4_music_art", "Pisces"),
]

NON_JAN_CUTOFF = {"GBR": 9, "JPN": 4}  # футбольные отсечки не 1 января

JAPAN_PERIODS = [  # (название, первый день, последний день), день = месяц*100 + число
    ("before_aries", 301, 320),
    ("aries_before_cutoff", 321, 401),
    ("aries_after_cutoff", 402, 419),
    ("aries_total", 321, 419),
]


def mh_internal(df: pd.DataFrame, flag: str, sign: str) -> dict:
    """MH-OR «знак × принадлежность к группе» по стратам страна×декада."""
    d = df.loc[df["birth_country"].notna(), ["birth_country", "decade", "sign", flag]]
    base = d.groupby(["birth_country", "decade"], observed=True).agg(
        N=("sign", "size"), S=("sign", lambda s: int((s == sign).sum())))
    grp = d[d[flag]].groupby(["birth_country", "decade"], observed=True).agg(
        n_g=("sign", "size"), o_g=("sign", lambda s: int((s == sign).sum())))
    t = base.join(grp, how="inner").fillna(0)
    a = t["o_g"].to_numpy(float)                # группа, знак
    b = (t["n_g"] - t["o_g"]).to_numpy(float)   # группа, не знак
    c = (t["S"] - t["o_g"]).to_numpy(float)     # не группа, знак
    dd = (t["N"] - t["n_g"] - c).to_numpy(float)
    keep = (a + b > 0) & (c + dd > 0)
    tables = np.stack([np.stack([a[keep], b[keep]]),
                       np.stack([c[keep], dd[keep]])])  # 2×2×k
    st = StratifiedTable(tables.astype(float))
    lo, hi = st.oddsratio_pooled_confint()
    return {"n_group": int(t["n_g"].sum()), "or_mh": float(st.oddsratio_pooled),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "p": float(st.test_null_odds().pvalue), "n_strata": int(keep.sum())}


def run_internal(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, flag, sign in PRIMARY_GROUPS:
        r = mh_internal(df, flag, sign)
        rows.append({"test": name, "sign": sign, "family": "confirmatory_H2_H4", **r})
        print(rows[-1])

    df = battery_mod.build_flags(df)
    for sign, rank, name, occs, qids in battery_mod.BATTERY:
        if occs is None:
            continue
        key = f"{sign}_{rank}"
        r = mh_internal(df, key, sign)
        rows.append({"test": f"battery_{key}", "sign": sign, "profession": name,
                     "family": "exploratory_battery", **r})
    out = pd.DataFrame(rows)
    for fam in out["family"].unique():
        m = out["family"] == fam
        out.loc[m, "p_fdr"] = bh_fdr(out.loc[m, "p"].tolist())
    out["equivalence"] = [equivalence_verdict(lo, hi)
                          for lo, hi in zip(out["ci_lo"], out["ci_hi"])]
    return out


def rae_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Овен у спортсменов: страны с отсечкой 1 января vs GBR/JPN (внешний контроль)."""
    rows = []
    g = df[df["h3_sports"] & df["iso3"].notna()]
    for label, mask in [
        ("jan1_cutoff_countries", ~g["iso3"].isin(NON_JAN_CUTOFF)),
        ("GBR_sep_cutoff", g["iso3"] == "GBR"),
        ("JPN_apr_cutoff", g["iso3"] == "JPN"),
    ]:
        strata = []
        for (iso3, decade), grp in g[mask].groupby(["iso3", "decade"]):
            probs = control_sign_probs(iso3, int(decade))
            if probs is None:
                continue
            strata.append({"n": len(grp), "obs": int((grp["sign"] == "Aries").sum()),
                           "p": float(probs["Aries"])})
        if not strata:
            continue
        res = observed_vs_expected(strata)
        st = offset_logit_or(strata)
        rows.append({"subset": label, "n": res["n"], "obs": res["obs"],
                     "exp": round(res["exp"], 1), "z": round(res["z"], 2),
                     "p": res["p"], "or_pooled": res["odds_ratio"],
                     "ci_lo": res["or_ci_lo"], "ci_hi": res["or_ci_hi"],
                     "or_strat": st["or"]})
        print(rows[-1])
    return pd.DataFrame(rows)


def japan_by_day(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Япония, март–апрель: наблюдаемое и ожидаемое число рождений по периодам и дням."""
    g = df[df["iso3"] == "JPN"]
    g = g.assign(md=g["month"] * 100 + g["day"])
    periods, daily = [], []
    for group, part in [("athletes", g[g["h3_sports"]]), ("others", g[~g["h3_sports"]])]:
        strata = [(grp["md"], control_day_probs("JPN", int(decade)))
                  for decade, grp in part.groupby("decade")]
        strata = [(md, p) for md, p in strata if p is not None]

        def compare(lo: int, hi: int) -> dict:
            return observed_vs_expected([
                {"n": len(md), "obs": int(md.between(lo, hi).sum()), "p": float(p.loc[lo:hi].sum())}
                for md, p in strata])

        for name, lo, hi in JAPAN_PERIODS:
            r = compare(lo, hi)
            periods.append({"group": group, "period": name, "first_day": lo, "last_day": hi,
                            "n": r["n"], "obs": r["obs"], "exp": round(r["exp"], 1),
                            "obs_to_exp": r["obs"] / r["exp"], "or": r["odds_ratio"],
                            "ci_lo": r["or_ci_lo"], "ci_hi": r["or_ci_hi"], "p": r["p"]})
        for day in [d for d in strata[0][1].index if 301 <= d <= 430]:
            r = compare(day, day)
            daily.append({"group": group, "month": day // 100, "day": day % 100, "obs": r["obs"],
                          "exp": round(r["exp"], 1), "obs_to_exp": r["obs"] / r["exp"]})
    return pd.DataFrame(periods), pd.DataFrame(daily)


def plot_rae(rae: pd.DataFrame) -> None:
    """OR Овна у спортсменов отдельно для Великобритании, Японии и остальных стран."""
    labels = {"GBR_sep_cutoff": ("Великобритания", "отсечка 1 сентября"),
              "JPN_apr_cutoff": ("Япония", "отсечка 2 апреля"),
              "jan1_cutoff_countries": ("Остальные страны", "условно 1 января")}
    t = rae.set_index("subset")
    rows = [{"label": label, "note": f"{cutoff}, {sample_note(t.at[key, 'n'])}",
             "or": t.at[key, "or_pooled"], "lo": t.at[key, "ci_lo"], "hi": t.at[key, "ci_hi"]}
            for key, (label, cutoff) in labels.items() if key in t.index]
    plot_odds_ratios(rows, "Овен среди спортсменов: страны с разными датами возрастной отсечки",
                     ROOT / "results/figures/H3_Aries_athletes_by_country.png")


def matched_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Разложение «внешний контроль vs внутренний бейзлайн» (ревью 2026-09-25):
    внешний тест покрывает только страты с сезонным контролем, внутренний — все,
    поэтому прямое сравнение смешивает замену контроля и состав выборки. Здесь
    внутренний MH считается отдельно на тех же покрытых стратах и на непокрытых."""
    keys = df[["iso3", "decade"]].drop_duplicates().dropna()
    covered_keys = {(i, int(d)) for i, d in zip(keys["iso3"], keys["decade"])
                    if control_sign_probs(i, int(d)) is not None}
    covered = pd.Series([(i, int(d)) in covered_keys if isinstance(i, str) else False
                         for i, d in zip(df["iso3"], df["decade"])], index=df.index)
    groups = PRIMARY_GROUPS + [("battery_Capricorn_2_engineers", "Capricorn_2", "Capricorn")]
    rows = []
    for name, flag, sign in groups:
        strata = []
        for (iso3, decade), grp in df[covered & df[flag]].groupby(["iso3", "decade"]):
            p = control_sign_probs(iso3, int(decade))
            strata.append({"n": len(grp), "obs": int((grp["sign"] == sign).sum()),
                           "p": float(p[sign])})
        ext = observed_vs_expected(strata)
        rows.append({"test": name, "comparison": "external_covered", "n_group": ext["n"],
                     "or": ext["odds_ratio"], "ci_lo": ext["or_ci_lo"],
                     "ci_hi": ext["or_ci_hi"], "p": ext["p"]})
        for label, part in [("internal_covered", df[covered]),
                            ("internal_uncovered", df[~covered]), ("internal_all", df)]:
            r = mh_internal(part, flag, sign)
            rows.append({"test": name, "comparison": label, "n_group": r["n_group"],
                         "or": r["or_mh"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                         "p": r["p"]})
    return pd.DataFrame(rows)


def main() -> None:
    df = load_analysis_frame(columns=["decade", "sign", "month", "day"])
    print(f"аналитическая выборка: {len(df)}")
    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    internal = run_internal(df)
    internal.to_csv(tables_dir / "internal_baseline.csv", index=False)
    print(internal.to_string(index=False))

    rae = rae_decomposition(df)
    rae.to_csv(tables_dir / "rae_decomposition.csv", index=False)
    plot_rae(rae)

    periods, daily = japan_by_day(df)
    periods.to_csv(tables_dir / "rae_japan_periods.csv", index=False)
    daily.to_csv(tables_dir / "rae_japan_daily.csv", index=False)
    plot_japan_daily(daily, periods, ROOT / "results/figures/H3_Japan_athletes_daily.png")
    print(periods.to_string(index=False))

    dec = matched_decomposition(battery_mod.build_flags(df))
    dec.to_csv(tables_dir / "internal_vs_external_matched.csv", index=False)
    print(dec.to_string(index=False))


if __name__ == "__main__":
    main()
