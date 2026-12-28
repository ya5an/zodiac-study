"""Статистическое ядро: обобщённый CMH, ожидаемые вероятности знаков из месячного
контроля (на уровне дней, PREREGISTRATION §5-6), тест и общий OR «наблюдаемое vs ожидаемое»."""

import calendar

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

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


def expected_day_probs(month_shares: pd.Series, exclude_jan1: bool = False,
                       excluded_days: tuple[int, ...] = ()) -> pd.DataFrame:
    """Вероятности дней года (колонка p_day) из месячных долей рождений,
    равномерно по дням месяца. Параметры — как в expected_sign_probs."""
    tbl = sign_day_table()
    days_in_month = tbl.groupby("month")["weight"].sum()
    tbl["p_day"] = tbl.apply(
        lambda r: month_shares[r["month"]] * r["weight"] / days_in_month[r["month"]], axis=1)
    if exclude_jan1 or excluded_days:
        excluded = tbl["day"].isin(excluded_days) | (exclude_jan1 & (tbl["month"] == 1) & (tbl["day"] == 1))
        tbl.loc[excluded, "p_day"] = 0.0
        tbl["p_day"] /= tbl["p_day"].sum()
    return tbl


def expected_sign_probs(month_shares: pd.Series, exclude_jan1: bool = False,
                        excluded_days: tuple[int, ...] = ()) -> pd.Series:
    """Вероятности знаков из месячных долей рождений (равномерно по дням месяца).

    month_shares: Series index=1..12, сумма = 1.
    exclude_jan1: условное распределение при «не рождён 1 января» — обязательно,
    когда наблюдаемая выборка исключает рождённых 1 января (иначе ожидание Козерога
    систематически завышено на ~1/29).
    Возвращает Series index=SIGNS, сумма = 1 (unit-тест: ±1e-9).
    """
    tbl = expected_day_probs(month_shares, exclude_jan1, excluded_days)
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


def homogeneous_association(table: np.ndarray, tol: float = 1e-10,
                            max_iter: int = 5000) -> dict:
    """Мультиномиальная логит-модель знака на категорию с фиксированными эффектами
    страты: logit P(s | c, k) = α_sk + β_sc. Для дискретных предикторов она
    эквивалентна лог-линейной модели однородной ассоциации [SK][CK][SC] на таблице
    счётов (Agresti, Categorical Data Analysis §8.6.2); подгонка — IPF.

    table: массив S×C×K (знак × категория × страта).
    LR-тест β = 0 — против условной независимости [SK][CK], df = (S-1)(C-1).
    beta: параметры взаимодействия знак×категория, центрированные по знакам и
          категориям (Σ_s β = Σ_c β = 0). Отдельный β_sc — НЕ лог-OR (в таблице 2×2
          β_11 = log OR / 4); условные OR — контрасты, см. pairwise_log_or.
    """
    T = np.asarray(table, dtype=float)
    m_sk, m_ck, m_sc = T.sum(1), T.sum(0), T.sum(2)
    mu = np.ones_like(T)
    for _ in range(max_iter):
        mu *= np.divide(m_sk, mu.sum(1), out=np.zeros_like(m_sk), where=mu.sum(1) > 0)[:, None, :]
        mu *= np.divide(m_ck, mu.sum(0), out=np.zeros_like(m_ck), where=mu.sum(0) > 0)[None, :, :]
        fit_sc = mu.sum(2)
        mu *= np.divide(m_sc, fit_sc, out=np.zeros_like(m_sc), where=fit_sc > 0)[:, :, None]
        # после шага [SC] его маргинал точен; сходимость — по двум другим
        # (до v1.4 проверялся только [SK], и цикл мог остановиться с несошедшимся [CK])
        gap = max(np.max(np.abs(mu.sum(1) - m_sk)), np.max(np.abs(mu.sum(0) - m_ck)))
        if gap < tol * max(1.0, m_sk.max()):
            break
    else:
        raise RuntimeError("IPF не сошёлся")
    n_k = T.sum((0, 1))
    mu0 = np.divide(m_sk[:, None, :] * m_ck[None, :, :], n_k,
                    out=np.zeros_like(T), where=n_k > 0)

    def g2(fit):
        pos = T > 0
        return 2 * float(np.sum(T[pos] * np.log(T[pos] / fit[pos])))

    S, C, _ = T.shape
    lr = g2(mu0) - g2(mu)
    df = (S - 1) * (C - 1)
    full = np.all(mu > 0, axis=(0, 1))  # страты, где все клетки подогнаны > 0
    L = np.log(mu[:, :, full])
    L = L - L.mean(0, keepdims=True) - L.mean(1, keepdims=True) + L.mean((0, 1), keepdims=True)
    beta = np.median(L, axis=2)  # в модели одинаково во всех стратах; медиана — от шума IPF
    return {"lr": lr, "df": df, "p": float(stats.chi2.sf(lr, df)),
            "beta": beta, "fitted": mu}


def pairwise_log_or(beta: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Все условные лог-OR модели однородной ассоциации: для знаков s<t и категорий c<d
    log OR = β_sc − β_sd − β_tc + β_td — шансы знака s против t в категории c
    против d, внутри страты (одинаковы во всех стратах). Работает и для массива
    бутстреп-реплик (..., S, C). Возвращает (контрасты [..., n_pairs], индексы (s, t, c, d))."""
    S, C = beta.shape[-2:]
    idx = [(s, t, c, d) for s in range(S) for t in range(s + 1, S)
           for c in range(C) for d in range(c + 1, C)]
    s, t, c, d = (np.array(x) for x in zip(*idx))
    b = np.asarray(beta)
    return b[..., s, c] - b[..., s, d] - b[..., t, c] + b[..., t, d], idx


def simultaneous_ci(est: np.ndarray, boot: np.ndarray, level: float = 0.95) -> tuple:
    """Одновременные CI для вектора оценок по бутстрепу (max-|t|): границы
    est ± q·se, где q — квантиль level от max_j |boot_j − est_j| / se_j по репликам.
    Покрывают все компоненты сразу с вероятностью ≈ level."""
    se = boot.std(axis=0, ddof=1)
    q = float(np.quantile(np.max(np.abs(boot - est) / se, axis=1), level))
    return est - q * se, est + q * se, q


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


def offset_logit_or(strata: list[dict]) -> dict:
    """Общий OR «наблюдаемое vs контроль» в биномиальной модели с offset:
    obs_i ~ Bin(n_i, π_i), logit π_i = logit p_i + β, p_i — фиксированная
    вероятность знака из контроля страты. Оценка β — ММП; стратификация
    сохраняется (в отличие от pooled-OR, не подвержено парадоксу Симпсона).

    Score-тест β=0 совпадает с observed_vs_expected, поэтому оценка, тест и CI
    согласованы. var_p (неопределённость контроля) входит в sandwich-дисперсию
    оценочного уравнения: Var U = Σ nπ(1-π) + Σ n² (∂π/∂p)² var_p, ∂π/∂p = π(1-π)/(p(1-p)).

    Заменяет mh_or_expected (до v1.3): то было взвешенное среднее стратных лог-OR
    с поправкой Холдейна, смещённое на разреженных стратах (не Mantel–Haenszel).
    """
    s = [x for x in strata if x["n"] > 0 and 0 < x["p"] < 1]
    if not s:
        return {"or": np.nan, "or_lo": np.nan, "or_hi": np.nan, "n_strata": 0}
    n = np.array([x["n"] for x in s], dtype=float)
    o = np.array([x["obs"] for x in s], dtype=float)
    p = np.array([x["p"] for x in s], dtype=float)
    var_p = np.array([x.get("var_p", 0.0) for x in s], dtype=float)
    offset = special.logit(p)
    if o.sum() == 0 or o.sum() == n.sum():  # МП-оценка на границе, β = ±∞
        return {"or": np.nan, "or_lo": np.nan, "or_hi": np.nan, "n_strata": len(s)}
    # U(β) = Σ(o - nπ) строго убывает по β: корень единственный
    beta = optimize.brentq(lambda b: np.sum(o - n * special.expit(offset + b)), -20, 20,
                           xtol=1e-14)
    pi = special.expit(offset + beta)
    info = np.sum(n * pi * (1 - pi))
    var_u = info + np.sum(n ** 2 * (pi * (1 - pi) / (p * (1 - p))) ** 2 * var_p)
    se = float(np.sqrt(var_u) / info)
    return {"or": float(np.exp(beta)), "or_lo": float(np.exp(beta - 1.96 * se)),
            "or_hi": float(np.exp(beta + 1.96 * se)), "n_strata": len(s)}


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
    """Поправка Бенджамини–Хохберга по вычисленным тестам. Пропуски сохраняются."""
    p = np.asarray(pvals, dtype=float)
    tested = np.flatnonzero(~np.isnan(p))
    order = tested[np.argsort(p[tested])]
    m = len(tested)
    adj = np.full(p.shape, np.nan)
    running = 1.0
    for rank_from_end, idx in enumerate(order[::-1]):
        rank = m - rank_from_end
        running = min(running, p[idx] * m / rank)
        adj[idx] = running
    return adj.tolist()
