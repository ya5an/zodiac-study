"""Валидация таксономии профессий (Amendment 2, ответ на пререг §8.3).

Стратегия: 100 замапленных QID, взвешенная по n_people выборка без замены
(ключи Гумбеля, seed фиксирован). Каждый маппинг проверен вручную на двух
уровнях: домен (используется в H1 и категоризации) и occupation (используется
в группах H2-H4/батарее). Вердикты ниже — результат ручной проверки
2026-07-12; при изменении seed/данных таблицу вердиктов нужно перепроверить.

Выход: results/tables/taxonomy_validation.csv + сводка error rate.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 20260712

# Ручные вердикты уровня ДОМЕНА (по умолчанию correct):
#   error      — домен неверен;
#   borderline — домен спорен, разумные таксономисты разошлись бы.
DOMAIN_VERDICTS = {
    "Q728711": ("error", "Playboy Playmate -> ACTOR/ARTS; корректно MODEL/PUBLIC FIGURE"),
    "Q11124885": ("error", "martial artist -> ACTOR/ARTS (голосование актёрами боевиков); "
                           "корректно MARTIAL ARTS/SPORTS"),
    "Q15296811": ("borderline", "draftsperson -> ARTS; технический чертёжник ближе к S&T"),
    "Q45199": ("borderline", "sailor -> MILITARY PERSONNEL; матрос не обязательно военный"),
}

# Вердикты уровня OCCUPATION при верном домене (imprecise = категория-сосед):
OCC_VERDICTS = {
    "Q3282637": ("imprecise", "film producer -> ACTOR; в словаре есть PRODUCER — "
                              "загрязняет группу H2 (актёры)"),
    "Q5137576": ("imprecise", "ice hockey coach -> HOCKEY PLAYER; есть COACH — "
                              "слегка загрязняет H-RAE Канада"),
    "Q7541856": ("imprecise", "ceramicist -> PAINTER; ближе SCULPTOR"),
    "Q1076502": ("imprecise", "choir director -> COMPOSER; ближе CONDUCTOR"),
    "Q212238": ("imprecise", "civil servant -> POLITICIAN; ближе PUBLIC WORKER"),
    "Q185351": ("imprecise", "jurist -> POLITICIAN; ближе LAWYER/JUDGE"),
    "Q6665249": ("imprecise", "judoka -> WRESTLER; домен верен"),
    "Q11569986": ("imprecise", "printmaker -> PAINTER; домен верен"),
    "Q2962070": ("imprecise", "production designer -> FILM DIRECTOR; домен верен"),
    "Q876864": ("imprecise", "editing staff -> WRITER; домен верен"),
}


def draw_sample() -> pd.DataFrame:
    tax = pd.read_csv(ROOT / "data" / "processed" / "occupation_taxonomy.csv")
    m = tax[tax["domain"].notna()].copy().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    w = (m["n_people"] / m["n_people"].sum()).to_numpy()
    keys = rng.gumbel(size=len(m)) + np.log(w)
    return m.loc[np.argsort(-keys)[:100]].copy()


def main() -> None:
    s = draw_sample()
    s["domain_verdict"] = "correct"
    s["occ_verdict"] = "correct"
    s["note"] = ""
    for qid, (v, note) in DOMAIN_VERDICTS.items():
        s.loc[s["qid"] == qid, ["domain_verdict", "note"]] = [v, note]
    for qid, (v, note) in OCC_VERDICTS.items():
        s.loc[s["qid"] == qid, ["occ_verdict", "note"]] = [v, note]

    out = s[["qid", "label", "n_people", "pantheon_occupation", "domain",
             "map_source", "domain_verdict", "occ_verdict", "note"]]
    out.to_csv(ROOT / "results" / "tables" / "taxonomy_validation.csv", index=False)

    n = len(out)
    err = (out["domain_verdict"] == "error").sum()
    bord = (out["domain_verdict"] == "borderline").sum()
    impr = (out["occ_verdict"] == "imprecise").sum()
    w_all = out["n_people"].sum()
    w_err = out.loc[out["domain_verdict"] == "error", "n_people"].sum()
    print(f"выборка: {n} QID (взвешенно по n_people, seed {SEED})")
    print(f"домен: ошибок {err} ({err/n:.0%}), спорных {bord}; "
          f"взвешенно по людям: {w_err/w_all:.2%}")
    print(f"occupation при верном домене: неточных {impr} ({impr/n:.0%})")
    print("вывод: доменная точность >=96% — грубая категоризация H1 надёжна; "
          "occupation-уровень (H2-H4) содержит ~10% категорий-соседей, что "
          "размывает группы к нулевой гипотезе (консервативно для поиска эффекта).")


if __name__ == "__main__":
    main()
