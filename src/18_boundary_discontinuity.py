"""Адверсариальная проверка v1.2: разрывы на границах знаков и чистота
внутреннего бейзлайна.

Мотивация. Против внутреннего бейзлайна несколько микроэффектов направлены
в сторону фольклора (Лев→актёры OR 1.021 p_fdr 0.023; Лев→политики p_fdr 0.012;
23/31 строк батареи с OR > 1). Астрологический механизм предсказывает, что
такие эффекты создают РАЗРЫВ доли группы ровно в день границы знака;
сезонность/RAE — плавную волну со ступенькой только на административной
отсечке. Два теста:

1. Ступенька: log-OR членства в группе между соседними 15-дневными окнами
   для КАЖДОГО из 365 возможных дней-разрезов (эмпирическая калибровка:
   экстремален ли скачок в день границы знака на фоне остальных дней).
   Дискриминирующий случай — спортсмены январских стран: астрология
   предсказывает ступеньку 21 марта (граница Овна), RAE — на отсечке
   (2 января; само 1 января исключено из выборки).

2. Контаминация внутреннего бейзлайна: спортсмены (25% выборки, избыток
   янв-мар из-за RAE) искажают бейзлайн остальных групп. Пересчёт MH-OR
   Лев×актёры и Лев×политики с бейзлайном без спортсменов.

Выходы: results/tables/boundary_discontinuity.csv,
        results/tables/internal_baseline_no_athletes.csv
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame

anomaly_mod = importlib.import_module("11_anomaly_investigation")
ib_mod = importlib.import_module("14_internal_baseline")

RESULTS = ROOT / "results" / "tables"

MONTH_OFF = np.concatenate([[0], np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])])


def doy_nonleap(month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """День года 1..365 по невисокосному календарю (29 февраля исключается до вызова)."""
    return MONTH_OFF[month - 1] + day


def jump_curve(is_group: np.ndarray, doy: np.ndarray, half: int = 15) -> np.ndarray:
    """log-OR членства в группе между окнами [t-half, t-1] и [t, t+half-1]
    (дни года, с закольцовкой через 31 декабря) для каждого дня-разреза t=1..365.

    Сглаживание Хальдейна (+0.5) в каждой клетке 2×2 — окна по ~15 дней
    могут быть малы для редких групп.
    """
    n_g = np.bincount(doy[is_group], minlength=366)[1:]
    n_a = np.bincount(doy, minlength=366)[1:]
    cg = np.concatenate([[0], np.cumsum(np.concatenate([n_g, n_g]))])
    ca = np.concatenate([[0], np.cumsum(np.concatenate([n_a, n_a]))])
    out = np.zeros(365)
    for t in range(365):
        r_g, r_a = cg[t + half] - cg[t], ca[t + half] - ca[t]
        lo = t - half + 365
        l_g, l_a = cg[lo + half] - cg[lo], ca[lo + half] - ca[lo]
        out[t] = np.log(((r_g + 0.5) / (r_a - r_g + 0.5))
                        / ((l_g + 0.5) / (l_a - l_g + 0.5)))
    return out


def boundary_rows(group: str, curve: np.ndarray, targets: list[tuple[str, int]]) -> list[dict]:
    rows = []
    for label, t in targets:
        j = curve[t - 1]
        rank = int((np.abs(curve) >= abs(j)).sum())
        rows.append({"group": group, "boundary": label, "doy": t,
                     "jump_log_or": round(j, 4), "step_or": round(float(np.exp(j)), 4),
                     "rank_of_365": rank,
                     "pct_days_more_extreme": round(rank / 365 * 100, 1),
                     "curve_sd": round(float(curve.std()), 4)})
        print(f"  {group} | {label}: OR ступеньки {np.exp(j):.3f}, "
              f"топ-{rank}/365 ({rank / 365 * 100:.1f}% дней экстремальнее)")
    return rows


def main() -> None:
    df = load_analysis_frame()
    print(f"аналитическая выборка: {len(df)}")
    tax = pd.read_csv(ROOT / "data" / "processed" / "occupation_taxonomy.csv", dtype=str)
    pat = anomaly_mod.qid_pattern(tax, occs=["POLITICIAN"])
    df["politician"] = df["occupations"].fillna("").str.contains(pat, regex=True)

    d = df[~((df["month"] == 2) & (df["day"] == 29))]
    dd = doy_nonleap(d["month"].to_numpy(), d["day"].to_numpy())

    # 1. ступеньки: границы Льва у актёров/политиков; Овен vs отсечка у спортсменов
    print("== Тест разрывов (15-дневные окна, калибровка по 365 дням-разрезам) ==")
    leo = [("вход в Льва 23 июля", int(doy_nonleap(np.array([7]), np.array([23]))[0])),
           ("выход из Льва 23 августа", int(doy_nonleap(np.array([8]), np.array([23]))[0]))]
    rows = []
    rows += boundary_rows("actors", jump_curve(d["h2_actor"].to_numpy(), dd), leo)
    rows += boundary_rows("politicians", jump_curve(d["politician"].to_numpy(), dd), leo)

    jan1 = d[d["iso3"].notna() & ~d["iso3"].isin(list(ib_mod.NON_JAN_CUTOFF))]
    curve = jump_curve(jan1["h3_sports"].to_numpy(),
                       doy_nonleap(jan1["month"].to_numpy(), jan1["day"].to_numpy()))
    rows += boundary_rows("athletes_jan1_countries", curve,
                          [("отсечка 2 января", 2),
                           ("граница Овна 21 марта", int(doy_nonleap(np.array([3]), np.array([21]))[0])),
                           ("граница Рыб 19 февраля", int(doy_nonleap(np.array([2]), np.array([19]))[0]))])
    pd.DataFrame(rows).to_csv(RESULTS / "boundary_discontinuity.csv", index=False)

    # 2. внутренний бейзлайн без спортсменов
    print("\n== Внутренний бейзлайн: с спортсменами vs без (Лев) ==")
    rows = []
    for label, flag in [("H2_Leo_actors", "h2_actor"), ("Leo_politicians", "politician")]:
        full = ib_mod.mh_internal(df, flag, "Leo")
        clean = ib_mod.mh_internal(df[~df["h3_sports"] | df[flag]], flag, "Leo")
        rows.append({"test": label, "sign": "Leo",
                     "or_with_athletes": round(full["or_mh"], 4),
                     "p_with_athletes": full["p"],
                     "or_no_athletes": round(clean["or_mh"], 4),
                     "ci_lo_no_athletes": round(clean["ci_lo"], 4),
                     "ci_hi_no_athletes": round(clean["ci_hi"], 4),
                     "p_no_athletes": clean["p"]})
        print(f"  {label}: {full['or_mh']:.4f} (p={full['p']:.4g}) -> "
              f"{clean['or_mh']:.4f} [{clean['ci_lo']:.4f}, {clean['ci_hi']:.4f}] "
              f"(p={clean['p']:.4g})")
    pd.DataFrame(rows).to_csv(RESULTS / "internal_baseline_no_athletes.csv", index=False)
    print("сохранено: boundary_discontinuity.csv, internal_baseline_no_athletes.csv")


if __name__ == "__main__":
    main()
