"""Валидация таксономии профессий (Amendment 2, ответ на пререг §8.3).

Стратегия: 100 замапленных QID, взвешенная по n_people выборка без замены
(ключи Гумбеля, seed фиксирован). Вердикты и источник оценки для конкретных сочетаний
QID, названия, домена и занятия хранятся в data/reference/taxonomy_review.csv.
Неизвестное назначение получает unreviewed, пустая профессия — unmapped.
При неверном или спорном домене профессия может быть not_assessed.

Выход: results/tables/taxonomy_validation.csv + сводка error rate.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260712

def draw_sample() -> pd.DataFrame:
    tax = pd.read_csv(ROOT / "data" / "processed" / "occupation_taxonomy.csv")
    m = tax[tax["domain"].notna()].copy().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    w = (m["n_people"] / m["n_people"].sum()).to_numpy()
    keys = rng.gumbel(size=len(m)) + np.log(w)
    return m.loc[np.argsort(-keys)[:100]].copy()


def assess(sample: pd.DataFrame, reviewed: pd.DataFrame) -> pd.DataFrame:
    keys = ["qid", "label", "domain", "pantheon_occupation"]
    out = sample.merge(reviewed[keys + ["domain_verdict", "occ_verdict", "note", "review_source"]],
                       on=keys, how="left", validate="one_to_one")
    out["domain_verdict"] = out["domain_verdict"].fillna("unreviewed")
    out["occ_verdict"] = out["occ_verdict"].fillna("unreviewed")
    out.loc[out["pantheon_occupation"].isna(), "occ_verdict"] = "unmapped"
    return out


def main() -> None:
    reviewed = pd.read_csv(ROOT / "data/reference/taxonomy_review.csv")
    out = assess(draw_sample(), reviewed)
    columns = ["qid", "label", "n_people", "pantheon_occupation", "domain", "map_source",
               "domain_verdict", "occ_verdict", "note", "review_source"]
    out.to_csv(ROOT / "results/tables/taxonomy_validation.csv", columns=columns, index=False)
    for level, eligible, errors in [
        ("domain_verdict", ["correct", "error", "borderline"], "error"),
        ("occ_verdict", ["correct", "imprecise"], "imprecise"),
    ]:
        assessed = out[level].isin(eligible)
        print(f"{level}: {out[level].eq(errors).sum()} ошибок/неточностей "
              f"из {assessed.sum()} оценённых; всего в выборке {len(out)}")
        print(out[level].value_counts().to_string())


if __name__ == "__main__":
    main()
