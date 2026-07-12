"""Статистическое ядро: обобщённый CMH, ожидаемые вероятности знаков из месячного
контроля (на уровне дней, PREREGISTRATION §5-6), MH-тест наблюдаемое vs ожидаемое."""

import calendar

import numpy as np
import pandas as pd
from scipy import stats

from utils import SIGNS, date_to_sign

LEAP_FRACTION = 0.2425  # доля високосных лет в григорианском цикле


def sign_day_table() -> pd.DataFrame:
    """Таблица (month, day) -> sign для всех 366 дней; 29 февраля имеет вес LEAP_FRACTION."""
    rows = []
    for m in range(1, 13):
        for d in range(1, calendar.monthrange(2000, m)[1] + 1):
            weight = LEAP_FRACTION if (m == 2 and d == 29) else 1.0
            rows.append({"month": m, "day": d, "sign": date_to_sign(m, d), "weight": weight})
    return pd.DataFrame(rows)


def expected_sign_probs(month_shares: pd.Series, exclude_jan1: bool = False) -> pd.Series:
    """Вероятности знаков из месячных долей рождений (равномерно по дням месяца).

    month_shares: Series index=1..12, сумма = 1.
    exclude_jan1: условное распределение при «не рождён 1 января» — обязательно,
    когда наблюдаемая выборка исключает рождённых 1 января (иначе ожидание Козерога
    систематически завышено на ~1/29).
    Возвращает Series index=SIGNS, сумма = 1 (unit-тест: ±1e-9).
    """
    tbl = sign_day_table()
    days_in_month = tbl.groupby("month")["weight"].sum()
    tbl["p_day"] = tbl.apply(
        lambda r: month_shares[r["month"]] * r["weight"] / days_in_month[r["month"]], axis=1)
    if exclude_jan1:
        jan1 = (tbl["month"] == 1) & (tbl["day"] == 1)
        tbl.loc[jan1, "p_day"] = 0.0
        tbl["p_day"] /= tbl["p_day"].sum()
    probs = tbl.groupby("sign")["p_day"].sum().reindex(SIGNS)
    assert abs(probs.sum() - 1.0) < 1e-9
    return probs


def sign_month_fractions() -> pd.DataFrame:
    """Матрица F (знак × месяц): доля дней месяца m, приходящаяся на знак s.
    p_sign = F @ month_shares. Используется для переноса межгодовой дисперсии
    месячных долей на уровень знаков: Var(p_sign) ≈ Σ_m F² Var(share_m)
    (ковариации месяцев игнорируются)."""
    tbl = sign_day_table()
    days = tbl.groupby("month")["weight"].sum()
    F = (tbl.groupby(["sign", "month"])["weight"].sum().unstack(fill_value=0.0)
         .div(days, axis=1).reindex(index=SIGNS, columns=range(1, 13), fill_value=0.0))
    return F


def expected_sign_var(month_share_var: pd.Series, n_years: pd.Series | int) -> pd.Series:
    """Дисперсия оценки вероятности знака из межгодовой дисперсии месячных долей.

    month_share_var: Series index=1..12 — var доли месяца по годам декады;
    n_years: число лет усреднения (Series по месяцам или скаляр).
    """
    F = sign_month_fractions()
    ny = n_years if np.isscalar(n_years) else n_years.reindex(range(1, 13))
    var_mean = month_share_var.reindex(range(1, 13)).fillna(0.0) / ny
    return (F ** 2) @ var_mean


def month_probs_exclude_jan1(month_shares: pd.Series) -> pd.Series:
    """Месячные доли рождений, условные на «не рождён 1 января»."""
    shares = month_shares.copy().astype(float)
    p_jan1 = shares[1] / 31.0
    shares[1] = shares[1] - p_jan1
    return shares / (1.0 - p_jan1)


def gcmh(tables: list[np.ndarray]) -> dict:
    """Обобщённый Cochran-Mantel-Haenszel тест (общая ассоциация R×C по K стратам).

    tables: список матриц счётов R×C (одинаковой формы).
    Возвращает stat, df, p. Реализация по Agresti, Categorical Data Analysis §7.5.3.
    """
    R, C = tables[0].shape
    dim = (R - 1) * (C - 1)
    G = np.zeros(dim)
    V = np.zeros((dim, dim))
    for T in tables:
        n = T.sum()
        if n < 2:
            continue
        r = T.sum(axis=1)  # row totals
        c = T.sum(axis=0)  # col totals
        E = np.outer(r, c) / n
        diff = (T - E)[:-1, :-1].ravel()
        # Cov(n_ij, n_i'j') = r_i(nδ-r_i') c_j(nδ-c_j') / (n²(n-1))  [Agresti §7.5.3]
        Vr = (np.diag(r[:-1]) * n - np.outer(r[:-1], r[:-1])) / n
        Vc = (np.diag(c[:-1]) * n - np.outer(c[:-1], c[:-1])) / n
        V += np.kron(Vr, Vc) / (n - 1)
        G += diff
    stat = float(G @ np.linalg.pinv(V) @ G)
    p = float(stats.chi2.sf(stat, dim))
    return {"stat": stat, "df": dim, "p": p, "n_strata": len(tables)}


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else np.nan


def observed_vs_expected(strata: list[dict]) -> dict:
    """Стратифицированный тест наблюдаемого числа знака против ожидаемого из контроля.

    strata: [{'n': размер группы в страте, 'obs': наблюдаемое число знака,
              'p': ожидаемая вероятность знака из контроля,
              'var_p': (опционально) дисперсия оценки p из контроля — межгодовая
                       вариация сезонности / число лет; учитывается как
                       дополнительный член n² var_p в дисперсии}]
    Возвращает z, p (двусторонний), OR (наблюдаемые шансы / ожидаемые шансы), 95% CI.
    """
    N = sum(s["n"] for s in strata)
    O = sum(s["obs"] for s in strata)
    E = sum(s["n"] * s["p"] for s in strata)
    var = sum(s["n"] * s["p"] * (1 - s["p"]) + s["n"] ** 2 * s.get("var_p", 0.0)
              for s in strata)
    z = (O - E) / np.sqrt(var) if var > 0 else np.nan
    p = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    orr = (O / (N - O)) / (E / (N - E)) if 0 < O < N and 0 < E < N else np.nan
    # 95% CI лог-OR через дельта-метод по O
    se_log = np.sqrt(var) * (N / (O * (N - O))) if 0 < O < N else np.nan
    lo, hi = (np.exp(np.log(orr) + s * 1.96 * se_log) for s in (-1, 1)) \
        if np.isfinite(orr) else (np.nan, np.nan)
    return {"n": N, "obs": O, "exp": E, "z": float(z), "p": float(p),
            "odds_ratio": float(orr), "or_ci_lo": float(lo), "or_ci_hi": float(hi)}


def mh_or_expected(strata: list[dict]) -> dict:
    """Mantel-Haenszel-стиль объединения стратных OR «наблюдаемое vs ожидаемое»
    (инверсно-дисперсионно взвешенное среднее лог-OR; коррекция Холдейна 0.5
    при нулевых клетках). Прямая реализация обещания PREREGISTRATION §6 —
    в отличие от pooled-OR не подвержено парадоксу Симпсона.
    """
    logs, ws = [], []
    for s in strata:
        n, o, p = s["n"], s["obs"], s["p"]
        e = n * p
        if n < 2 or e <= 0 or e >= n:
            continue
        o_adj, corr = (o + 0.5, 1.0) if (o == 0 or o == n) else (o, 0.0)
        n_adj = n + corr
        log_or = np.log((o_adj / (n_adj - o_adj)) / (e / (n - e)))
        # var(log odds) ≈ 1/(np(1-p)) по ожидаемым счётам
        v = 1.0 / (n * p * (1 - p)) + s.get("var_p", 0.0) / (p * (1 - p)) ** 2
        logs.append(log_or)
        ws.append(1.0 / v)
    if not ws:
        return {"or_mh": np.nan, "or_mh_lo": np.nan, "or_mh_hi": np.nan, "n_strata": 0}
    logs, ws = np.asarray(logs), np.asarray(ws)
    m = float((logs * ws).sum() / ws.sum())
    se = float(1.0 / np.sqrt(ws.sum()))
    return {"or_mh": float(np.exp(m)), "or_mh_lo": float(np.exp(m - 1.96 * se)),
            "or_mh_hi": float(np.exp(m + 1.96 * se)), "n_strata": int(len(ws))}


def equivalence_verdict(ci_lo: float, ci_hi: float, sesoi: float = 1.10) -> str:
    """Вердикт эквивалентности против SESOI (двусторонне: [1/sesoi, sesoi]).

    'null_confirmed'  — весь 95% CI внутри зоны эквивалентности;
    'effect'          — весь CI вне зоны (эффект >= SESOI);
    'underpowered'    — CI пересекает границу зоны: нельзя ни подтвердить ноль,
                        ни заявить эффект (правильный вердикт для малых групп).
    """
    if not (np.isfinite(ci_lo) and np.isfinite(ci_hi)):
        return "underpowered"
    lo_band, hi_band = 1.0 / sesoi, sesoi
    if lo_band <= ci_lo and ci_hi <= hi_band:
        return "null_confirmed"
    if ci_lo >= hi_band or ci_hi <= lo_band:
        return "effect"
    return "underpowered"


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg корректировка."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 1.0
    for rank_from_end, idx in enumerate(order[::-1]):
        rank = m - rank_from_end
        running = min(running, p[idx] * m / rank)
        adj[idx] = running
    return adj.tolist()
