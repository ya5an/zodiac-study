"""Адверсариальная проверка v1.2: разрывы на границах знаков и чистота
внутреннего бейзлайна.

Мотивация. Против внутреннего бейзлайна несколько микроэффектов направлены
в сторону популярных утверждений (Лев→актёры OR 1.021 p_fdr 0.023; Лев→политики
p_fdr 0.012; 23/31 строк набора с OR > 1). Астрологический механизм предсказывает, что
такие эффекты создают РАЗРЫВ доли группы ровно в день границы знака;
сезонность/RAE — плавную волну со ступенькой только на административной
отсечке. Два теста:

1. Ступенька, два расчёта:
   а) описательная диагностика формы: log-OR членства в группе между соседними
      15-дневными окнами для КАЖДОГО из 365 дней-разрезов и ранг дня границы.
      Разность окон реагирует и на плавный сезонный наклон, ранги не имеют
      нулевого распределения — это не тест;
   б) модель локального тренда и скачка (local_jump) в окне ±30 дней вокруг
      заранее названных дат: скачок δ с 95% CI и вердиктом против SESOI.
      Проверяется 7 дат; CI не поправлены на множественность: для общего вывода
      «ни на одной границе нет скачка ≥ SESOI» поправка не нужна (intersection–
      union), для утверждения о скачке на отдельной дате она была бы нужна.
   в) устойчивость (Amendment 7): та же модель на сетке SPEC_GRID — окна ±20/30/45
      дней × линейный/квадратичный тренд; equivalence_all_specs — вердикт,
      одинаковый во всех шести, иначе spec_sensitive.
   Дискриминирующий случай — спортсмены январских стран: астрология
   предсказывает ступеньку 21 марта (граница Овна), RAE — на отсечке
   (2 января; само 1 января исключено из выборки).

2. Контаминация внутреннего бейзлайна: спортсмены (25% выборки, избыток
   янв-мар из-за RAE) искажают бейзлайн остальных групп. Пересчёт MH-OR
   Лев×актёры и Лев×политики с бейзлайном без спортсменов. Рыбы×музыка/искусство
   добавлены 2026-12-29 после просмотра результатов (поправка 11).

Выходы: results/tables/boundary_discontinuity.csv, results/tables/boundary_spec_grid.csv,
        results/tables/internal_baseline_no_athletes.csv
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import load_analysis_frame
from stats_lib import equivalence_verdict

anomaly_mod = importlib.import_module("11_anomaly_investigation")
ib_mod = importlib.import_module("14_internal_baseline")

RESULTS = ROOT / "results" / "tables"

BANDWIDTH = 30  # дней по каждую сторону разреза; выбрано до подгонки модели, не подбиралось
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


def local_jump(is_group: np.ndarray, doy: np.ndarray, t0: int, bw: int = BANDWIDTH,
               degree: int = 1) -> dict:
    """Модель локального тренда и скачка на дневных счётах в окне [t0-bw, t0+bw-1]:
    logit P(группа | день) = полином степени degree по x с отдельными
    коэффициентами по обе стороны + δ·1[x≥0], x = день − t0 (degree=1:
    a + b·x + c·x·1[x≥0] + δ·1[x≥0]; закольцовка через 31 декабря).
    δ — лог-OR скачка в день t0; SE умножается на √(Pearson χ²/df) — дневные
    счёты сверхдисперсны (округление дат в источниках)."""
    n_g = np.bincount(doy[is_group], minlength=366)[1:]
    n_a = np.bincount(doy, minlength=366)[1:]
    x = np.arange(-bw, bw)
    days = (t0 - 1 + x) % 365
    after = (x >= 0).astype(float)
    cols = [np.ones_like(x, dtype=float)]
    for k in range(1, degree + 1):
        cols += [x ** k, x ** k * after]
    X = np.column_stack(cols + [after])
    y = np.column_stack([n_g[days], n_a[days] - n_g[days]])
    keep = n_a[days] > 0  # 1 января исключено из выборки
    fit = sm.GLM(y[keep], X[keep], family=sm.families.Binomial()).fit()
    scale = max(1.0, fit.pearson_chi2 / fit.df_resid)
    d, se = float(fit.params[-1]), float(fit.bse[-1] * np.sqrt(scale))
    return {"jump_or": np.exp(d), "jump_ci_lo": np.exp(d - 1.96 * se),
            "jump_ci_hi": np.exp(d + 1.96 * se), "overdispersion": scale}


# Сетка спецификаций (Amendment 7, задана после того, как ревью показало
# чувствительность к окну и тренду): вердикт «ноль подтверждён»/«эффект» считается
# устойчивым, только если он одинаков во всех шести.
SPEC_GRID = [(bw, deg) for bw in (20, 30, 45) for deg in (1, 2)]


def robust_verdict(verdicts: list[str]) -> str:
    if all(v == "null_confirmed" for v in verdicts):
        return "null_confirmed"
    if all(v == "effect" for v in verdicts):
        return "effect"
    return "spec_sensitive"


def boundary_rows(group: str, curve: np.ndarray, targets: list[tuple[str, int]],
                  is_group: np.ndarray, doy: np.ndarray, grid: list[dict]) -> list[dict]:
    rows = []
    for label, t in targets:
        verdicts = []
        for bw, deg in SPEC_GRID:
            g = local_jump(is_group, doy, t, bw=bw, degree=deg)
            v = equivalence_verdict(g["jump_ci_lo"], g["jump_ci_hi"])
            verdicts.append(v)
            grid.append({"group": group, "boundary": label, "bandwidth": bw,
                         "trend_degree": deg, **{k: round(x, 4) for k, x in g.items()},
                         "equivalence": v})
        j = curve[t - 1]
        rank = int((np.abs(curve) >= abs(j)).sum())
        lj = local_jump(is_group, doy, t)
        rows.append({"group": group, "boundary": label, "doy": t,
                     "jump_log_or": round(j, 4), "step_or": round(float(np.exp(j)), 4),
                     "rank_of_365": rank,
                     "pct_days_more_extreme": round(rank / 365 * 100, 1),
                     "curve_sd": round(float(curve.std()), 4),
                     **{k: round(v, 4) for k, v in lj.items()},
                     "equivalence": equivalence_verdict(lj["jump_ci_lo"], lj["jump_ci_hi"]),
                     "equivalence_all_specs": robust_verdict(verdicts)})
        print(f"  {group} | {label}: OR ступеньки {np.exp(j):.3f}, "
              f"топ-{rank}/365 ({rank / 365 * 100:.1f}% дней экстремальнее); "
              f"модель скачка {lj['jump_or']:.3f} [{lj['jump_ci_lo']:.3f}, {lj['jump_ci_hi']:.3f}]")
    return rows


def main() -> None:
    df = load_analysis_frame(columns=["decade", "month", "day", "sign"])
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
    rows, grid = [], []
    for group, flag in [("actors", "h2_actor"), ("politicians", "politician")]:
        g = d[flag].to_numpy()
        rows += boundary_rows(group, jump_curve(g, dd), leo, g, dd, grid)

    jan1 = d[d["iso3"].notna() & ~d["iso3"].isin(list(ib_mod.NON_JAN_CUTOFF))]
    g_sp = jan1["h3_sports"].to_numpy()
    dd_sp = doy_nonleap(jan1["month"].to_numpy(), jan1["day"].to_numpy())
    rows += boundary_rows("athletes_jan1_countries", jump_curve(g_sp, dd_sp),
                          [("отсечка 2 января", 2),
                           ("граница Овна 21 марта", int(doy_nonleap(np.array([3]), np.array([21]))[0])),
                           ("граница Рыб 19 февраля", int(doy_nonleap(np.array([2]), np.array([19]))[0]))],
                          g_sp, dd_sp, grid)
    pd.DataFrame(rows).to_csv(RESULTS / "boundary_discontinuity.csv", index=False)
    pd.DataFrame(grid).to_csv(RESULTS / "boundary_spec_grid.csv", index=False)

    # 2. внутренний бейзлайн без спортсменов
    print("\n== Внутренний бейзлайн: со спортсменами vs без ==")
    rows = []
    for label, flag, sign in [("H2_Leo_actors", "h2_actor", "Leo"),
                              ("Leo_politicians", "politician", "Leo"),
                              ("H4_Pisces_music_art", "h4_music_art", "Pisces")]:
        full = ib_mod.mh_internal(df, flag, sign)
        clean = ib_mod.mh_internal(df[~df["h3_sports"] | df[flag]], flag, sign)
        rows.append({"test": label, "sign": sign,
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
