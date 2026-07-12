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


def test_mh_or_expected_agrees_with_pooled_on_homogeneous_strata():
    from stats_lib import mh_or_expected
    strata = [{"n": 1000, "obs": 120, "p": 0.08} for _ in range(5)]
    res = mh_or_expected(strata)
    pooled = observed_vs_expected(strata)
    assert res["or_mh"] == pytest.approx(pooled["odds_ratio"], rel=0.05)


def test_mh_or_expected_resists_simpson():
    """Pooled-OR искажается смесью страт с разной распространённостью знака,
    MH — нет: в обеих стратах истинный OR = 1."""
    from stats_lib import mh_or_expected
    strata = [
        {"n": 10000, "obs": 2000, "p": 0.20},  # высокая p, большая страта
        {"n": 500, "obs": 25, "p": 0.05},      # низкая p, маленькая
    ]
    res = mh_or_expected(strata)
    assert res["or_mh"] == pytest.approx(1.0, abs=0.02)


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
