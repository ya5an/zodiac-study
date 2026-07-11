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
              'p': ожидаемая вероятность знака из контроля}]
    Возвращает z, p (двусторонний), OR (наблюдаемые шансы / ожидаемые шансы), 95% CI.
    """
    N = sum(s["n"] for s in strata)
    O = sum(s["obs"] for s in strata)
    E = sum(s["n"] * s["p"] for s in strata)
    var = sum(s["n"] * s["p"] * (1 - s["p"]) for s in strata)
    z = (O - E) / np.sqrt(var) if var > 0 else np.nan
    p = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    orr = (O / (N - O)) / (E / (N - E)) if 0 < O < N and 0 < E < N else np.nan
    # 95% CI лог-OR через дельта-метод по O
    se_log = np.sqrt(var) * (N / (O * (N - O))) if 0 < O < N else np.nan
    lo, hi = (np.exp(np.log(orr) + s * 1.96 * se_log) for s in (-1, 1)) \
        if np.isfinite(orr) else (np.nan, np.nan)
    return {"n": N, "obs": O, "exp": E, "z": float(z), "p": float(p),
            "odds_ratio": float(orr), "or_ci_lo": float(lo), "or_ci_hi": float(hi)}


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
