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
