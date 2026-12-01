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
S6  h1_multinomial  — H1 мультиномиальной логистической регрессией знака на категорию
                      с фиксированными эффектами страна×декада (обещание §1). Эффект —
                      все 1848 попарных условных OR «знак s vs t × категория c vs d»
                      внутри страт (в отличие от pooled V), одновременные 95% CI
                      (max-|t| бутстреп); вердикт против SESOI по каждому контрасту.
                      Детали: results/tables/h1_multinomial.csv.

Во всех сценариях H2–H4 рядом с pooled-OR считается стратифицированный OR
(or_strat: биномиальная модель с offset logit p контроля, stats_lib.offset_logit_or).

Все строки получают эквивалентностный вердикт против SESOI (OR 1.10):
null_confirmed / effect / underpowered (см. stats_lib.equivalence_verdict).

Выход: results/tables/sensitivity.csv, results/tables/h1_multinomial.csv
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import control_sign_probs, control_sign_var, julian_risk_mask, load_analysis_frame
from stats_lib import (bh_fdr, equivalence_verdict, homogeneous_association, observed_vs_expected,
                       offset_logit_or, pairwise_log_or, simultaneous_ci)
from utils import SIGNS

primary = importlib.import_module("05_analysis_primary")

GROUPS = [
    ("H2_Leo_actors", "h2_actor", "Leo"),
    ("H3_Aries_military", "h3_military", "Aries"),
    ("H3_Aries_athletes", "h3_sports", "Aries"),
    ("H4_Pisces_music_art", "h4_music_art", "Pisces"),
]

def strata_for(df, mask, sign, exclude_jan1=True, with_var=False, excluded_days=()):
    strata = []
    g = df[mask & df["iso3"].notna()]
    for (iso3, decade), grp in g.groupby(["iso3", "decade"]):
        probs = control_sign_probs(iso3, int(decade), exclude_jan1, excluded_days)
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


N_BOOT = 1000


def summary_verdict(verdicts: pd.Series) -> str:
    """Сводный вердикт по всем контрастам: хотя бы один effect — effect; все в зоне
    эквивалентности — null_confirmed; иначе underpowered."""
    if (verdicts == "effect").any():
        return "effect"
    return "null_confirmed" if (verdicts == "null_confirmed").all() else "underpowered"


def h1_multinomial(df):
    """S6: условные OR знак×категория из мультиномиальной модели с FE страна×декада.

    Эстиманд — все попарные условные OR (знак s против t в категории c против d,
    внутри страты): 66 пар знаков × 28 пар категорий = 1848 контрастов
    (stats_lib.pairwise_log_or). CI — одновременные (max-|t| по параметрическому
    бутстрепу), поэтому вердикт по всему семейству учитывает множественность;
    вердикт SESOI применяется к обычным OR, как в §6.

    Два вида CI (Amendment 7): модельные (параметрический бутстреп, условно на
    наблюдаемые страны) и кластерные — страны пересэмплируются с возвращением
    целиком, со всеми своими стратами страна×декада, модель подгоняется заново.
    Кластерные отвечают на вопрос, обобщается ли контраст на другие страны;
    вердикт equivalence_cluster — по ним.
    """
    sub, cats = primary.h1_subset(df[["birth_country", "decade", "sign", "category_primary"]])
    grouped = sub.groupby(["birth_country", "decade"])
    strata = grouped.ngroup().to_numpy()
    stratum_country = pd.factorize(
        pd.Series(list(grouped.groups.keys())).str[0])[0]  # страна каждой страты
    s_idx = pd.Categorical(sub["sign"], categories=SIGNS).codes
    c_idx = pd.Categorical(sub["category_primary"], categories=cats).codes
    T = np.zeros((len(SIGNS), len(cats), strata.max() + 1))
    np.add.at(T, (s_idx, c_idx, strata), 1)
    res = homogeneous_association(T)
    est, pairs = pairwise_log_or(res["beta"])

    # параметрический бутстреп из подогнанной модели: счёты знаков в каждой
    # клетке категория×страта ~ Multinomial(n_ck, μ_ck / n_ck)
    rng = np.random.default_rng(20260925)
    n_ck = T.sum(0)
    has = n_ck > 0
    pvals = np.moveaxis(res["fitted"], 0, -1)[has] / n_ck[has][:, None]
    boot = []
    for _ in range(N_BOOT):
        Tb = np.zeros_like(T)
        Tb_view = np.moveaxis(Tb, 0, -1)
        Tb_view[has] = rng.multinomial(n_ck[has].astype(np.int64), pvals)
        boot.append(homogeneous_association(Tb)["beta"])
    boot, _ = pairwise_log_or(np.stack(boot))
    lo, hi, q = simultaneous_ci(est, boot)
    print(f"S6: {len(est)} контрастов, критическое значение max-|t| = {q:.2f}")

    # кластерный бутстреп по странам
    by_country = [np.flatnonzero(stratum_country == k) for k in range(stratum_country.max() + 1)]
    cboot = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(by_country), size=len(by_country))
        cboot.append(homogeneous_association(T[:, :, np.concatenate([by_country[k] for k in pick])])["beta"])
    cboot, _ = pairwise_log_or(np.stack(cboot))
    ok = np.isfinite(cboot).all(axis=1)
    clo, chi, cq = simultaneous_ci(est, cboot[ok])
    print(f"S6 по странам: {len(by_country)} стран, {ok.sum()}/{N_BOOT} реплик, "
          f"критическое значение {cq:.2f}")

    detail = pd.DataFrame([
        {"sign_a": SIGNS[s], "sign_b": SIGNS[t], "category_a": cats[c], "category_b": cats[d],
         "cond_or": np.exp(est[j]), "sim_ci_lo": np.exp(lo[j]), "sim_ci_hi": np.exp(hi[j]),
         "equivalence": equivalence_verdict(np.exp(lo[j]), np.exp(hi[j])),
         "cluster_ci_lo": np.exp(clo[j]), "cluster_ci_hi": np.exp(chi[j]),
         "equivalence_cluster": equivalence_verdict(np.exp(clo[j]), np.exp(chi[j]))}
        for j, (s, t, c, d) in enumerate(pairs)])
    # ориентация «OR ≥ 1» для читаемости: меняем местами знаки
    flip = detail["cond_or"] < 1
    detail.loc[flip, ["sign_a", "sign_b"]] = detail.loc[flip, ["sign_b", "sign_a"]].to_numpy()
    detail.loc[flip, ["cond_or", "sim_ci_lo", "sim_ci_hi", "cluster_ci_lo", "cluster_ci_hi"]] = \
        1 / detail.loc[flip, ["cond_or", "sim_ci_hi", "sim_ci_lo",
                              "cluster_ci_hi", "cluster_ci_lo"]].to_numpy()
    detail = detail.sort_values("cond_or", ascending=False).reset_index(drop=True)
    extreme = detail.iloc[0]
    row = {"scenario": "S6_h1_multinomial", "hypothesis": "H1_sign_x_category_MNL_FE",
           "n": len(sub), "p": res["p"], "effect": extreme["cond_or"],
           "effect_type": "max_pairwise_cond_or", "ci_lo": extreme["sim_ci_lo"],
           "ci_hi": extreme["sim_ci_hi"], "n_strata": T.shape[2],
           "equivalence": extreme["equivalence"],
           "family_equivalence": summary_verdict(detail["equivalence"])}
    # p остаётся модельным LR-тестом из строки S6; кластерный тест не считается,
    # поэтому в кластерной строке p пуст (ревью v1.7)
    cluster_row = {**row, "scenario": "S6_h1_multinomial_country_cluster", "p": np.nan,
                   "ci_lo": extreme["cluster_ci_lo"], "ci_hi": extreme["cluster_ci_hi"],
                   "equivalence": extreme["equivalence_cluster"],
                   "family_equivalence": summary_verdict(detail["equivalence_cluster"])}
    return row, cluster_row, detail


def group_rows(scenario, df, exclude_jan1=True, with_var=False, excluded_days=()):
    rows = []
    for name, flag, sign in GROUPS:
        strata = strata_for(df, df[flag], sign, exclude_jan1, with_var, excluded_days)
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
    df1 = load_analysis_frame(exclude_jan1=False, columns=["decade", "year", "sign", "n_categories"])
    print(f"S1 jan1_included: n={len(df1)}")
    rows.append(h1_row("S1_jan1_included", df1))
    rows += group_rows("S1_jan1_included", df1, exclude_jan1=False)

    df = df1.loc[~df1["born_jan1"]]
    del df1

    # S2: только настоящий P19
    df2 = df[df["country_source"] == "place_of_birth"]
    print(f"S2 p19_only: n={len(df2)}")
    rows.append(h1_row("S2_p19_only", df2))
    rows += group_rows("S2_p19_only", df2)

    del df2

    # S3: исключение мультикатегорийных (только H1 — группы H2-H4 флаговые)
    df3 = df[df["n_categories"] == 1]
    print(f"S3 single_category: n={len(df3)}")
    rows.append(h1_row("S3_single_category", df3))

    del df3

    # S4: исключение юлиански-рисковых когорт
    df4 = df[~julian_risk_mask(df)]
    print(f"S4 no_julian_risk: n={len(df4)} (исключено {len(df) - len(df4)})")
    rows.append(h1_row("S4_no_julian_risk", df4))
    rows += group_rows("S4_no_julian_risk", df4)

    del df4

    # S5: неопределённость контроля в CI (основная выборка)
    print("S5 control_var")
    rows += group_rows("S5_control_var", df, with_var=True)

    # S6: мультиномиальная регрессия H1 с FE страна×декада
    print("S6 h1_multinomial")
    s6, s6_cluster, detail = h1_multinomial(df)
    rows += [s6, s6_cluster]
    print(detail["equivalence"].value_counts().to_string())
    print(detail["equivalence_cluster"].value_counts().to_string())

    # Бейзлайн для сравнения: основная спецификация
    rows.append(h1_row("S0_baseline", df))
    rows += group_rows("S0_baseline", df)

    out = pd.DataFrame(rows)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "tables" / "sensitivity.csv", index=False)
    # Оценки без рисковых когорт для проверки чувствительности и правила §3.6.
    strict = out.loc[out["scenario"].eq("S4_no_julian_risk")].drop(columns="family_equivalence")
    strict["p_fdr"] = bh_fdr(strict["p"].tolist())
    strict.to_csv(ROOT / "results/tables/primary_julian_excluded.csv", index=False)
    detail.to_csv(ROOT / "results" / "tables" / "h1_multinomial.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
