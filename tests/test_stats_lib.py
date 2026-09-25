import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stats_lib import bh_fdr, expected_sign_probs, gcmh, observed_vs_expected


def test_expected_sign_probs_sum_to_one():
    """Требование PREREGISTRATION §5: сумма вероятностей 12 знаков = 1 ± 1e-9."""
    uniform = pd.Series([1 / 12] * 12, index=range(1, 13))
    probs = expected_sign_probs(uniform)
    assert abs(probs.sum() - 1.0) < 1e-9
    assert len(probs) == 12
    # при равномерных месяцах вероятность знака примерно пропорциональна его длине
    assert probs.between(0.070, 0.095).all()


def test_expected_sign_probs_seasonal():
    shares = pd.Series([0.2, 0.2, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1],
                       index=range(1, 13))
    probs = expected_sign_probs(shares)
    assert abs(probs.sum() - 1.0) < 1e-9
    assert probs["Aquarius"] > probs["Leo"]  # зимний пик рождений -> больше Водолеев


def test_expected_sign_probs_exclude_jan1():
    """Условное на «не 1 января» распределение: Козерог ниже, сумма = 1."""
    from stats_lib import month_probs_exclude_jan1
    uniform = pd.Series([1 / 12] * 12, index=range(1, 13))
    full = expected_sign_probs(uniform)
    cond = expected_sign_probs(uniform, exclude_jan1=True)
    assert abs(cond.sum() - 1.0) < 1e-9
    assert cond["Capricorn"] < full["Capricorn"]
    assert cond["Leo"] > full["Leo"]  # прочие знаки чуть выше после ренормировки
    # согласованность месячной версии
    m = month_probs_exclude_jan1(uniform)
    assert abs(m.sum() - 1.0) < 1e-9
    assert m[1] < uniform[1] / uniform.sum() * (12 / 12)


def test_gcmh_null():
    rng = np.random.default_rng(7)
    tables = [rng.multinomial(500, np.ones(12) / 12, size=4).T for _ in range(20)]
    res = gcmh(tables)
    assert res["df"] == 33
    assert res["p"] > 0.001  # нет систематической ассоциации


def test_gcmh_association():
    rng = np.random.default_rng(7)
    tables = []
    for _ in range(10):
        base = rng.multinomial(300, np.ones(12) / 12, size=3).T.astype(float)
        base[0, 0] += 60  # знак 0 систематически чаще в категории 0
        tables.append(base)
    assert gcmh(tables)["p"] < 1e-6


def test_observed_vs_expected_null():
    strata = [{"n": 1000, "obs": 80, "p": 0.08} for _ in range(5)]
    res = observed_vs_expected(strata)
    assert abs(res["z"]) < 0.01
    assert res["or_ci_lo"] < 1 < res["or_ci_hi"]


def test_observed_vs_expected_excess():
    strata = [{"n": 1000, "obs": 120, "p": 0.08} for _ in range(5)]
    res = observed_vs_expected(strata)
    assert res["z"] > 4
    assert res["odds_ratio"] > 1.4


def test_bh_fdr():
    adj = bh_fdr([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_offset_or_equals_pooled_on_homogeneous_strata():
    from stats_lib import offset_logit_or
    strata = [{"n": 1000, "obs": 120, "p": 0.08} for _ in range(5)]
    res = offset_logit_or(strata)
    pooled = observed_vs_expected(strata)
    assert res["or"] == pytest.approx(pooled["odds_ratio"], rel=1e-9)


def test_offset_or_review_counterexample():
    """Контрпример ревью 2026-09-18: общий p, obs 10/50 из 100. Прежняя функция
    давала 3.0; ММП = MH = (60/140)/(0.1/0.9) = 3.857."""
    from stats_lib import offset_logit_or
    strata = [{"n": 100, "obs": 10, "p": 0.1}, {"n": 100, "obs": 50, "p": 0.1}]
    assert offset_logit_or(strata)["or"] == pytest.approx(27 / 7, rel=1e-9)


def test_offset_or_resists_simpson():
    """Pooled-OR искажается смесью страт с разной распространённостью знака,
    стратифицированная модель — нет: в обеих стратах истинный OR = 1."""
    from stats_lib import offset_logit_or
    strata = [
        {"n": 10000, "obs": 2000, "p": 0.20},  # высокая p, большая страта
        {"n": 500, "obs": 25, "p": 0.05},      # низкая p, маленькая
    ]
    assert offset_logit_or(strata)["or"] == pytest.approx(1.0, abs=1e-9)


def test_offset_or_calibrated_on_sparse_strata():
    """Под нулём на многих разреженных стратах (как H3a: сотни страт по 1-30 человек)
    оценка несмещена, а 95% CI покрывает 1 примерно в 95% случаев. Прежняя
    mh_or_expected здесь давала заметное смещение вниз и покрытие ~80%."""
    from stats_lib import offset_logit_or
    rng = np.random.default_rng(20260925)
    n = rng.integers(1, 30, size=200)
    p = rng.uniform(0.07, 0.10, size=200)
    covered, logs = 0, []
    for _ in range(1000):
        obs = rng.binomial(n, p)
        r = offset_logit_or([{"n": int(a), "obs": int(b), "p": float(c)}
                             for a, b, c in zip(n, obs, p)])
        covered += r["or_lo"] <= 1 <= r["or_hi"]
        logs.append(np.log(r["or"]))
    assert 0.93 <= covered / 1000 <= 0.97
    assert abs(np.mean(logs)) < 0.01


def test_offset_or_var_p_widens_ci_only():
    from stats_lib import offset_logit_or
    base = [{"n": 5000, "obs": 460, "p": 0.085}, {"n": 3000, "obs": 240, "p": 0.08}]
    infl = [{**s, "var_p": 1e-5} for s in base]
    a, b = offset_logit_or(base), offset_logit_or(infl)
    assert a["or"] == pytest.approx(b["or"], rel=1e-12)
    assert b["or_lo"] < a["or_lo"] and b["or_hi"] > a["or_hi"]


def test_observed_vs_expected_var_p_widens_ci():
    base = [{"n": 10000, "obs": 830, "p": 0.08} for _ in range(3)]
    infl = [{**s, "var_p": 1e-5} for s in base]
    r0, r1 = observed_vs_expected(base), observed_vs_expected(infl)
    assert (r1["or_ci_hi"] - r1["or_ci_lo"]) > (r0["or_ci_hi"] - r0["or_ci_lo"])
    assert abs(r1["z"]) < abs(r0["z"])


def test_equivalence_verdict():
    from stats_lib import equivalence_verdict
    assert equivalence_verdict(0.98, 1.02) == "null_confirmed"
    assert equivalence_verdict(1.15, 1.30) == "effect"
    assert equivalence_verdict(0.95, 1.20) == "underpowered"
    assert equivalence_verdict(0.80, 0.99) == "underpowered"  # дефицит за SESOI не исключён
    assert equivalence_verdict(float("nan"), float("nan")) == "underpowered"


def test_expected_sign_var_scales_with_years():
    from stats_lib import expected_sign_var
    var_m = pd.Series([1e-6] * 12, index=range(1, 13))
    v1 = expected_sign_var(var_m, 1)
    v10 = expected_sign_var(var_m, 10)
    assert (v1 > 0).all()
    assert v10.sum() == pytest.approx(v1.sum() / 10)


def _simulate_sck(rng, beta, n_ck, alpha):
    """Счёты S×C×K из logit P(s|c,k) = alpha[s,k] + beta[s,c]."""
    eta = alpha[:, None, :] + beta[:, :, None]
    prob = np.exp(eta) / np.exp(eta).sum(0, keepdims=True)
    S, C, K = prob.shape
    T = np.zeros((S, C, K))
    for c in range(C):
        for k in range(K):
            T[:, c, k] = rng.multinomial(n_ck[c, k], prob[:, c, k])
    return T


def test_homogeneous_association_matches_statsmodels_mnlogit():
    """IPF-подгонка = ММП мультиномиальной логит-модели с дамми страт."""
    import statsmodels.api as sm
    from stats_lib import homogeneous_association
    rng = np.random.default_rng(1)
    S, C, K = 3, 2, 4
    beta = np.array([[0.3, -0.3], [0.0, 0.0], [-0.3, 0.3]])
    T = _simulate_sck(rng, beta, rng.integers(80, 150, size=(C, K)),
                      rng.normal(0, 0.3, size=(S, K)))
    res = homogeneous_association(T)
    rows = [(s, c, k) for s in range(S) for c in range(C) for k in range(K)
            for _ in range(int(T[s, c, k]))]
    y = np.array([r[0] for r in rows])
    X = np.column_stack([np.array([r[1] for r in rows]) == 1] +
                        [np.array([r[2] for r in rows]) == k for k in range(K)]).astype(float)
    fit = sm.MNLogit(y, X).fit(disp=0, tol=1e-12, maxiter=500)
    fit0 = sm.MNLogit(y, X[:, 1:]).fit(disp=0, tol=1e-12, maxiter=500)
    assert res["lr"] == pytest.approx(2 * (fit.llf - fit0.llf), rel=1e-6)
    # β знаков 1, 2 против знака 0 для категории 1 против категории 0
    b = res["beta"]
    contrast = (b[1:, 1] - b[1:, 0]) - (b[0, 1] - b[0, 0])
    assert contrast == pytest.approx(fit.params[0], rel=1e-5)


def test_homogeneous_association_recovers_beta_and_null():
    from stats_lib import gcmh, homogeneous_association
    rng = np.random.default_rng(2)
    S, C, K = 12, 4, 30
    n_ck = rng.integers(300, 900, size=(C, K))
    alpha = rng.normal(0, 0.2, size=(S, K))
    beta = np.zeros((S, C))
    beta[0, 0], beta[0, 1] = 0.2, -0.2
    beta -= beta.mean(0, keepdims=True) + beta.mean(1, keepdims=True) - beta.mean()
    res = homogeneous_association(_simulate_sck(rng, beta, n_ck, alpha))
    assert res["df"] == 33 and res["p"] < 1e-6
    assert res["beta"][0, 0] == pytest.approx(beta[0, 0], abs=0.06)
    null = _simulate_sck(rng, np.zeros((S, C)), n_ck, alpha)
    r0 = homogeneous_association(null)
    g = gcmh([null[:, :, k] for k in range(K)])
    assert r0["lr"] == pytest.approx(g["stat"], rel=0.05)


def test_pairwise_log_or_is_true_conditional_or():
    """Повторное ревью 2026-09-25: exp(β) — не OR. В 2×2 β_11 = log OR / 4
    (1.21 → 1.0488); контраст pairwise_log_or даёт сам OR."""
    from stats_lib import homogeneous_association, pairwise_log_or
    T = np.array([[110000, 100000], [100000, 110000]], dtype=float)[:, :, None]
    beta = homogeneous_association(T)["beta"]
    assert np.exp(beta[0, 0]) == pytest.approx(1.21 ** 0.25, rel=1e-9)
    lor, idx = pairwise_log_or(beta)
    assert idx == [(0, 1, 0, 1)]
    assert np.exp(lor[0]) == pytest.approx(1.21, rel=1e-9)


def test_pairwise_log_or_matches_stratum_table_or():
    """Без трёхфакторного взаимодействия контраст = OR 2×2 в каждой страте."""
    from stats_lib import homogeneous_association, pairwise_log_or
    rng = np.random.default_rng(5)
    S, C, K = 4, 3, 6
    beta = rng.normal(0, 0.2, size=(S, C))
    alpha = rng.normal(0, 0.3, size=(S, K))
    eta = alpha[:, None, :] + beta[:, :, None]
    mu = 1000 * np.exp(eta) / np.exp(eta).sum(0, keepdims=True)  # точные ожидания
    lor, idx = pairwise_log_or(homogeneous_association(mu)["beta"])
    for j, (s, t, c, d) in enumerate(idx):
        table_or = np.log(mu[s, c] * mu[t, d] / (mu[s, d] * mu[t, c]))  # по всем стратам
        assert lor[j] == pytest.approx(table_or, abs=1e-6)


def test_simultaneous_ci_covers_all_components():
    from stats_lib import simultaneous_ci
    rng = np.random.default_rng(6)
    m, covered = 200, 0
    se = rng.uniform(0.5, 2.0, size=m)
    for _ in range(300):
        est = rng.normal(0, se)
        boot = est + rng.normal(0, se, size=(1000, m))
        lo, hi, q = simultaneous_ci(est, boot)
        covered += np.all((lo <= 0) & (0 <= hi))
    assert 0.92 <= covered / 300 <= 0.98
    assert q > 1.96  # шире поточечных
