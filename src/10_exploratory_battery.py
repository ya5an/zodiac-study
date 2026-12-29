"""Exploratory-набор H-EXP: 36 популярных утверждений «знак -> профессия»
(data/zodiac_profession_hypotheses.csv, PREREGISTRATION §10, амендмент 1).

Операционализация зафиксирована здесь ДО запуска. Тест — наблюдаемое vs ожидаемое
число целевого знака (сезонный контроль, страты iso3×декада), FDR внутри набора.

Выход: results/tables/exploratory_battery.csv,
       results/figures/H-EXP_popular_claims.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame
from figures import claim_status, plot_claims_by_sign
from stats_lib import bh_fdr, observed_vs_expected
from analysis_prep import control_sign_probs

# Операционализация: pantheon-профессии (occs) и/или прямые P106 QID (qids).
# testable=False — адекватной категории в данных 1900-1990 нет.
BATTERY = [
    ("Aries", 1, "предприниматель", {"BUSINESSPERSON"}, set()),
    ("Aries", 2, "спортсмен/тренер [dup H3b]", {"__SPORTS_DOMAIN__"}, set()),
    ("Aries", 3, "военный/спасатель [dup H3a]", {"MILITARY PERSONNEL"}, set()),
    ("Taurus", 1, "финансист/банкир", set(), {"Q806798", "Q1979607"}),
    ("Taurus", 2, "дизайнер", {"DESIGNER", "FASHION DESIGNER"}, set()),
    ("Taurus", 3, "шеф-повар/ресторатор", {"CHEF"}, set()),
    ("Gemini", 1, "журналист", {"JOURNALIST"}, set()),
    ("Gemini", 2, "маркетолог/PR/SMM", None, None),
    ("Gemini", 3, "учитель", set(),
     {"Q37226", "Q2251335", "Q1231865", "Q974144", "Q1056391"}),
    ("Cancer", 1, "медсестра/врач", {"PHYSICIAN", "NURSE"}, set()),
    ("Cancer", 2, "психолог/терапевт", {"PSYCHOLOGIST"}, set()),
    ("Cancer", 3, "воспитатель/учитель", set(),
     {"Q37226", "Q2251335", "Q1231865", "Q974144", "Q1056391"}),
    ("Leo", 1, "актёр/артист [dup H2]", {"ACTOR"}, set()),
    ("Leo", 2, "политик", {"POLITICIAN"}, set()),
    ("Leo", 3, "ивент-менеджер", None, None),
    ("Virgo", 1, "редактор", set(), {"Q1607826"}),
    ("Virgo", 2, "аналитик данных", None, None),
    ("Virgo", 3, "фармацевт/врач", {"PHYSICIAN"}, {"Q105186"}),
    ("Libra", 1, "юрист/адвокат", {"LAWYER", "JUDGE"}, set()),
    ("Libra", 2, "дизайнер", {"DESIGNER", "FASHION DESIGNER"}, set()),
    ("Libra", 3, "дипломат", {"DIPLOMAT"}, set()),
    ("Scorpio", 1, "детектив/следователь (прокси: полицейский)", set(), {"Q384593"}),
    ("Scorpio", 2, "психолог", {"PSYCHOLOGIST"}, set()),
    ("Scorpio", 3, "хирург", set(), {"Q774306"}),
    ("Sagittarius", 1, "преподаватель/профессор", set(), {"Q1622272", "Q121594"}),
    ("Sagittarius", 2, "гид/туризм", None, None),
    ("Sagittarius", 3, "тревел-блогер", None, None),
    ("Capricorn", 1, "руководитель/CEO", {"BUSINESSPERSON"}, set()),
    ("Capricorn", 2, "инженер/архитектор", {"ENGINEER", "ARCHITECT"}, set()),
    ("Capricorn", 3, "финансист", set(), {"Q806798", "Q1979607"}),
    ("Aquarius", 1, "IT/программист", {"COMPUTER SCIENTIST"}, {"Q5482740"}),
    ("Aquarius", 2, "учёный/изобретатель (домен науки)", {"__SCIENCE_DOMAIN__"},
     {"Q205375"}),
    ("Aquarius", 3, "общественный деятель", {"SOCIAL ACTIVIST"}, set()),
    ("Pisces", 1, "музыкант/художник [dup H4]",
     {"MUSICIAN", "SINGER", "COMPOSER", "CONDUCTOR", "PAINTER", "SCULPTOR",
      "PHOTOGRAPHER"}, set()),
    ("Pisces", 2, "психолог", {"PSYCHOLOGIST"}, set()),
    ("Pisces", 3, "актёр", {"ACTOR"}, set()),
]


SIGN_NAMES = {
    "Aries": "Овен", "Taurus": "Телец", "Gemini": "Близнецы", "Cancer": "Рак", "Leo": "Лев",
    "Virgo": "Дева", "Libra": "Весы", "Scorpio": "Скорпион", "Sagittarius": "Стрелец",
    "Capricorn": "Козерог", "Aquarius": "Водолей", "Pisces": "Рыбы",
}
# Подписи графика: кто на самом деле входит в группу (коды — в BATTERY).
# У одинаковых групп подпись одна, даже если утверждения о них сформулированы по-разному.
PLOT_LABELS = {
    "Aries_1": "бизнесмены", "Aries_2": "спортсмены и тренеры", "Aries_3": "военные",
    "Taurus_1": "финансисты и банкиры", "Taurus_2": "дизайнеры", "Taurus_3": "повара",
    "Gemini_1": "журналисты", "Gemini_3": "педагоги",
    "Cancer_1": "врачи и медсёстры", "Cancer_2": "психологи", "Cancer_3": "педагоги",
    "Leo_1": "актёры", "Leo_2": "политики",
    "Virgo_1": "редакторы", "Virgo_3": "врачи и фармацевты",
    "Libra_1": "юристы", "Libra_2": "дизайнеры", "Libra_3": "дипломаты",
    "Scorpio_1": "полицейские", "Scorpio_2": "психологи", "Scorpio_3": "хирурги",
    "Sagittarius_1": "преподаватели вузов",
    "Capricorn_1": "бизнесмены", "Capricorn_2": "инженеры и архитекторы",
    "Capricorn_3": "финансисты и банкиры",
    "Aquarius_1": "ИТ-специалисты", "Aquarius_2": "учёные и изобретатели",
    "Aquarius_3": "общественные деятели",
    "Pisces_1": "музыканты и художники", "Pisces_2": "психологи", "Pisces_3": "актёры",
}


def plot_battery(tab: pd.DataFrame, people: int) -> None:
    tested = tab[tab["testable"].eq(True)]
    rows = [{"sign": SIGN_NAMES[r.sign], "label": PLOT_LABELS[r.pair], "or": r.odds_ratio,
             "lo": r.or_ci_lo, "hi": r.or_ci_hi,
             "status": claim_status(r.or_ci_lo, r.or_ci_hi, r.p_fdr)}
            for r in tested.itertuples()]
    plot_claims_by_sign(rows, people, len(tab) - len(tested),
                        ROOT / "results" / "figures" / "H-EXP_popular_claims.png")


def build_flags(df: pd.DataFrame) -> pd.DataFrame:
    tax = pd.read_csv(ROOT / "data" / "processed" / "occupation_taxonomy.csv",
                      dtype={"qid": str})
    occ_d = tax.dropna(subset=["pantheon_occupation"]).set_index("qid")[
        "pantheon_occupation"].to_dict()
    dom_d = tax.dropna(subset=["domain"]).set_index("qid")["domain"].to_dict()

    specs = []
    for sign, rank, name, occs, qids in BATTERY:
        if occs is None:
            continue
        specs.append((f"{sign}_{rank}", occs, qids))
    flags = {key: np.zeros(len(df), dtype=bool) for key, _, _ in specs}
    for i, occs_str in enumerate(df["occupations"].fillna("")):
        qs = occs_str.split("|") if occs_str else []
        occ_set = {occ_d[q] for q in qs if q in occ_d}
        dom_set = {dom_d[q] for q in qs if q in dom_d}
        q_set = set(qs)
        for key, occs, qids in specs:
            hit = bool(occ_set & occs) or bool(q_set & qids)
            if "__SPORTS_DOMAIN__" in occs:
                hit = hit or ("SPORTS" in dom_set)
            if "__SCIENCE_DOMAIN__" in occs:
                hit = hit or ("SCIENCE & TECHNOLOGY" in dom_set)
            if hit:
                flags[key][i] = True
    for k, v in flags.items():
        df[k] = v
    return df


def main() -> None:
    df = load_analysis_frame(columns=["decade", "sign"])
    df = build_flags(df)
    rows = []
    counted = np.zeros(len(df), dtype=bool)  # кто вошёл хотя бы в один тест
    for sign, rank, name, occs, qids in BATTERY:
        if occs is None:
            rows.append({"pair": f"{sign}_{rank}", "profession": name, "sign": sign,
                         "testable": False})
            continue
        key = f"{sign}_{rank}"
        mask = df[key] & df["iso3"].notna()
        strata = []
        for (iso3, decade), grp in df[mask].groupby(["iso3", "decade"]):
            probs = control_sign_probs(iso3, int(decade))
            if probs is None:
                continue
            counted[df.index.get_indexer(grp.index)] = True
            strata.append({"n": len(grp), "obs": int((grp["sign"] == sign).sum()),
                           "p": float(probs[sign])})
        if not strata:
            rows.append({"pair": key, "profession": name, "sign": sign,
                         "testable": False})
            continue
        r = observed_vs_expected(strata)
        rows.append({"pair": key, "profession": name, "sign": sign, "testable": True,
                     "n": r["n"], "obs": r["obs"], "exp": round(r["exp"], 1),
                     "z": round(r["z"], 2), "p": r["p"],
                     "odds_ratio": round(r["odds_ratio"], 4),
                     "or_ci_lo": round(r["or_ci_lo"], 4),
                     "or_ci_hi": round(r["or_ci_hi"], 4),
                     "low_power": r["n"] < 5000})
    tab = pd.DataFrame(rows)
    tested = tab["testable"].fillna(False)
    pvals = tab.loc[tested, "p"].tolist()
    tab.loc[tested, "p_fdr"] = bh_fdr(pvals)
    tab.to_csv(ROOT / "results" / "tables" / "exploratory_battery.csv", index=False)
    plot_battery(tab, int(counted.sum()))
    show = tab[tested].sort_values("p_fdr")
    print(show[["pair", "profession", "n", "obs", "exp", "odds_ratio", "p",
                "p_fdr", "low_power"]].to_string(index=False))
    n_sig = int((tab.loc[tested, "p_fdr"] < 0.05).sum())
    n_sesoi = int(((tab.loc[tested, "p_fdr"] < 0.05)
                   & (tab.loc[tested, "odds_ratio"] >= 1.10)).sum())
    print(f"\nтестируемых пар: {int(tested.sum())} из {len(tab)}; "
          f"FDR<0.05: {n_sig}; из них с OR>=SESOI 1.10: {n_sesoi}; "
          f"разных людей в тестах: {int(counted.sum())}")


if __name__ == "__main__":
    main()
