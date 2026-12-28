"""Первичный конфирматорный анализ (PREREGISTRATION §1, §6).

H1: GCMH знак × категория по стратам страна×декада.
H2-H4: наблюдаемое vs ожидаемое (из сезонного контроля) число целевого знака,
стратифицированно по iso3×decade.
FDR Бенджамини-Хохберга по вычислимым тестам семейства {H1..H4}.

Выход: results/tables/primary_results.csv, results/figures/H*_obs_vs_exp.png,
results/figures/H2-H4_odds_ratios.png (сводный график для README)
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import MIN_CATEGORY, MIN_STRATUM, control_sign_probs, load_analysis_frame
from figures import inside_zone, plot_odds_ratios, sample_note
from stats_lib import bh_fdr, cramers_v, gcmh
from utils import SIGNS

RESULTS = ROOT / "results"
CLAIMS = {
    "H2_Leo_actors": "Лев — актёры",
    "H3_Aries_military": "Овен — военные",
    "H3_Aries_athletes": "Овен — спортсмены",
    "H4_Pisces_music_art": "Рыбы — музыка и искусство",
}


def h1_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Выборка H1: категории >= MIN_CATEGORY, страты страна×декада >= MIN_STRATUM."""
    cats = df["category_primary"].value_counts()
    cats = cats[cats >= MIN_CATEGORY].index.tolist()
    sub = df[df["category_primary"].isin(cats) & df["birth_country"].notna()]
    strata_sizes = sub.groupby(["birth_country", "decade"]).size()
    good = strata_sizes[strata_sizes >= MIN_STRATUM].index
    sub = sub.set_index(["birth_country", "decade"]).loc[good].reset_index()
    return sub, cats


def run_h1(df: pd.DataFrame) -> dict:
    sub, cats = h1_subset(df[["birth_country", "decade", "sign", "category_primary"]])

    if sub.empty or sub["category_primary"].nunique() < 2:
        return {"stat": np.nan, "df": 0, "p": np.nan, "n": len(sub),
                "n_categories": len(cats), "n_strata": sub.groupby(["birth_country", "decade"]).ngroups,
                "cramers_v_pooled": np.nan}

    group = sub.groupby(["birth_country", "decade"]).ngroup().to_numpy()
    sign = pd.Categorical(sub["sign"], categories=SIGNS).codes.astype(np.int64)
    category = pd.Categorical(sub["category_primary"], categories=cats).codes
    n_strata = int(group.max()) + 1
    cell = (group * len(SIGNS) + sign) * len(cats) + category
    counts = np.bincount(cell, minlength=n_strata * len(SIGNS) * len(cats))
    tables = counts.reshape(n_strata, len(SIGNS), len(cats))
    res = gcmh(tables)
    pooled = tables.sum(axis=0)
    res["cramers_v_pooled"] = cramers_v(pooled)
    res["n"] = int(sub.shape[0])
    res["n_categories"] = len(cats)
    return res


def strata_for_group(df: pd.DataFrame, mask: pd.Series, target_sign: str):
    """Страты iso3×decade с контролем: n, obs целевого знака, ожидаемая вероятность."""
    strata = []
    missing_iso = int((mask & df["iso3"].isna()).sum())
    missing_decade = 0
    g = df[mask & df["iso3"].notna()]
    for (iso3, decade), grp in g.groupby(["iso3", "decade"]):
        probs = control_sign_probs(iso3, int(decade))
        if probs is None:
            missing_decade += len(grp)
            continue
        strata.append({"n": len(grp), "obs": int((grp["sign"] == target_sign).sum()),
                       "p": float(probs[target_sign]),
                       "probs_all": probs, "iso3": iso3, "decade": decade})
    return strata, {"skipped_missing_iso3": missing_iso,
                    "skipped_missing_seasonal": missing_decade,
                    "skipped_no_control": missing_iso + missing_decade}


def plot_group(df, mask, strata, name):
    g = df[mask & df["iso3"].notna()]
    covered = {(s["iso3"], s["decade"]) for s in strata}
    g = g[[t in covered for t in zip(g["iso3"], g["decade"])]]
    obs = g["sign"].value_counts().reindex(SIGNS, fill_value=0)
    exp = sum(s["n"] * s["probs_all"] for s in strata)
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, obs, 0.4, label="наблюдаемое")
    ax.bar(x + 0.2, exp, 0.4, label="ожидаемое (сезонный контроль)")
    ax.set_xticks(x, SIGNS, rotation=45, ha="right")
    ax.set_title(name)
    ax.legend()
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / f"{name}_obs_vs_exp.png", dpi=120)
    plt.close(fig)


def plot_claims(tab: pd.DataFrame) -> None:
    """Сводный график OR для утверждений H2–H4."""
    rows = []
    for _, r in tab[tab["hypothesis"].isin(CLAIMS)].iterrows():
        lo, hi = map(float, r["or_ci"].strip("[]").split(", "))
        rows.append({"label": CLAIMS[r["hypothesis"]], "note": sample_note(r["n"]),
                     "or": r["odds_ratio"], "lo": lo, "hi": hi})
    title = ("Все отклонения меньше порога практической значимости" if inside_zone(rows)
             else "Отношения шансов для проверенных утверждений")
    plot_odds_ratios(rows, title, RESULTS / "figures" / "H2-H4_odds_ratios.png")


def main() -> None:
    from stats_lib import observed_vs_expected

    df = load_analysis_frame(columns=["decade", "sign"])
    print(f"аналитическая выборка: {len(df)}")

    rows = []
    h1 = run_h1(df)
    print("H1:", h1)
    rows.append({"hypothesis": "H1_sign_x_category_CMH", **{k: h1[k] for k in
                 ("stat", "df", "p", "n", "n_strata", "cramers_v_pooled")}})

    groups = [
        ("H2_Leo_actors", "h2_actor", "Leo"),
        ("H3_Aries_military", "h3_military", "Aries"),
        ("H3_Aries_athletes", "h3_sports", "Aries"),
        ("H4_Pisces_music_art", "h4_music_art", "Pisces"),
    ]
    for name, flag, sign in groups:
        strata, skipped = strata_for_group(df, df[flag], sign)
        if not strata:
            print(f"{name}: нет страт с контролем")
            continue
        res = observed_vs_expected(strata)
        res.update(skipped)
        print(name, res)
        rows.append({"hypothesis": name, "stat": res["z"], "df": np.nan, "p": res["p"],
                     "n": res["n"], "n_strata": len(strata),
                     "odds_ratio": res["odds_ratio"],
                     "or_ci": f"[{res['or_ci_lo']:.3f}, {res['or_ci_hi']:.3f}]",
                     "obs": res["obs"], "exp": round(res["exp"], 1),
                     **skipped})
        plot_group(df, df[flag], strata, name)

    tab = pd.DataFrame(rows)
    tab["p_fdr"] = bh_fdr(tab["p"].tolist())
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    tab.to_csv(RESULTS / "tables" / "primary_results.csv", index=False)
    plot_claims(tab)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
