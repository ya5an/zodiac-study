"""Отрицательные контроли (PREREGISTRATION §7): те же тесты на бессмысленных признаках.

- чётность дня месяца × категория (GCMH по тем же стратам);
- день недели рождения × категория;
- последняя цифра года × категория (чувствительна к внутридекадным когортным трендам —
  интерпретировать с этой оговоркой, см. отчёт);
- перестановочный контроль: знак перемешивается внутри страт, распределение GCMH-статистики
  должно соответствовать χ² с теми же df, доля p<0.05 ~ 5%.

«Значимость» контролей = систематическая ошибка методологии.
Выход: results/tables/negative_controls.csv
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import importlib

from analysis_prep import MIN_CATEGORY, MIN_STRATUM, load_analysis_frame
from stats_lib import gcmh

primary = importlib.import_module("05_analysis_primary")

N_PERMUTATIONS = 200


def gcmh_for_variable(df: pd.DataFrame, var: str) -> dict:
    cats = df["category_primary"].value_counts()
    cats = cats[cats >= MIN_CATEGORY].index.tolist()
    sub = df.loc[df["category_primary"].isin(cats) & df["birth_country"].notna(),
                 ["birth_country", "decade", "category_primary", var]]
    sizes = sub.groupby(["birth_country", "decade"]).size()
    good = sizes[sizes >= MIN_STRATUM].index
    sub = sub.set_index(["birth_country", "decade"]).loc[good].reset_index()
    levels = sorted(sub[var].unique())
    tables = [pd.crosstab(g[var], g["category_primary"])
              .reindex(index=levels, columns=cats, fill_value=0).to_numpy()
              for _, g in sub.groupby(["birth_country", "decade"])]
    return gcmh(tables)


def permutation_control(df: pd.DataFrame, n_perm: int = N_PERMUTATIONS) -> dict:
    cats = df["category_primary"].value_counts()
    cats = cats[cats >= MIN_CATEGORY].index.tolist()
    sub = df.loc[df["category_primary"].isin(cats) & df["birth_country"].notna(),
                 ["birth_country", "decade", "category_primary", "sign"]]
    sizes = sub.groupby(["birth_country", "decade"]).size()
    good = sizes[sizes >= MIN_STRATUM].index
    sub = sub.set_index(["birth_country", "decade"]).loc[good].reset_index()

    rng = np.random.default_rng(20260711)
    strata_codes = sub.groupby(["birth_country", "decade"]).ngroup().to_numpy()
    order = np.argsort(strata_codes, kind="stable")
    sub = sub.iloc[order].reset_index(drop=True)
    strata_codes = strata_codes[order]
    bounds = np.flatnonzero(np.r_[1, np.diff(strata_codes)]).tolist() + [len(sub)]

    from utils import SIGNS
    signs = pd.Categorical(sub["sign"], categories=SIGNS).codes.astype(np.int64)
    category = pd.Categorical(sub["category_primary"], categories=cats).codes
    n_signs, n_categories = len(SIGNS), len(cats)
    n_strata = len(bounds) - 1
    # При перестановке меняется только знак. Считаем те же таблицы K×S×C,
    # что crosstab по каждой страте, с одинаковыми порядком строк и seed.
    cell_base = strata_codes * (n_signs * n_categories) + category
    n_cells = n_strata * n_signs * n_categories
    pvals = []
    for it in range(n_perm):
        for lo, hi in zip(bounds, bounds[1:]):
            rng.shuffle(signs[lo:hi])
        counts = np.bincount(cell_base + signs * n_categories, minlength=n_cells)
        tables = counts.reshape(n_strata, n_signs, n_categories)
        pvals.append(gcmh(tables)["p"])
        if (it + 1) % 50 == 0:
            print(f"  permutation {it + 1}/{n_perm}", flush=True)
    pvals = np.array(pvals)
    return {"n_perm": n_perm, "share_p_below_05": float((pvals < 0.05).mean()),
            "min_p": float(pvals.min()), "ks_uniform_p": float(
                __import__("scipy.stats", fromlist=["kstest"]).kstest(pvals, "uniform").pvalue)}


def main() -> None:
    df = load_analysis_frame(columns=["decade", "year", "month", "day", "sign"])
    df["day_parity"] = np.where(df["day"] % 2 == 0, "even", "odd")
    df["weekday"] = [dt.date(y, m, d).weekday()
                     for y, m, d in zip(df["year"], df["month"], df["day"])]
    df["year_last_digit"] = df["year"] % 10

    rows = []
    for var in ("day_parity", "weekday", "year_last_digit"):
        r = gcmh_for_variable(df, var)
        rows.append({"control": var, **r})
        print(rows[-1], flush=True)
    perm = permutation_control(df)
    rows.append({"control": "permuted_sign", **perm})
    print(perm)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "negative_controls.csv",
                              index=False)


if __name__ == "__main__":
    main()
