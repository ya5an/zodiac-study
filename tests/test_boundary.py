"""Тесты jump_curve из 18_boundary_discontinuity.py."""

import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

bd = importlib.import_module("18_boundary_discontinuity")


def test_doy_nonleap():
    assert bd.doy_nonleap(np.array([1]), np.array([1]))[0] == 1
    assert bd.doy_nonleap(np.array([7]), np.array([23]))[0] == 204
    assert bd.doy_nonleap(np.array([12]), np.array([31]))[0] == 365


def test_jump_curve_flat_share():
    """Постоянная доля группы по всем дням -> все скачки ~0."""
    rng = np.random.default_rng(0)
    doy = np.repeat(np.arange(1, 366), 100)
    is_group = rng.random(len(doy)) < 0.2
    curve = bd.jump_curve(is_group, doy)
    assert len(curve) == 365
    assert np.abs(curve).max() < 0.5  # только биномиальный шум

def _synthetic(group_per_day: np.ndarray, total_per_day: int = 200):
    """doy/is_group: total_per_day людей в каждый день, первые k — группа."""
    doy = np.repeat(np.arange(1, 366), total_per_day)
    within = np.tile(np.arange(total_per_day), 365)
    return np.repeat(group_per_day, total_per_day) > within, doy


def test_jump_curve_detects_step():
    """Ступенька доли группы в день t -> максимум |скачка| ровно в t."""
    per_day = np.where(np.arange(1, 366) >= 100, 40, 20)  # 10% -> 20% с doy=100
    is_group, doy = _synthetic(per_day)
    curve = bd.jump_curve(is_group, doy)
    assert int(np.argmax(np.abs(curve))) + 1 == 100
    assert curve[99] > 0

def test_jump_curve_wraparound():
    """Ступенька на 1 января корректно сравнивает окно декабря с окном января."""
    per_day = np.where(np.arange(1, 366) <= 15, 40, 20)  # избыток в первые 15 дней
    is_group, doy = _synthetic(per_day)
    curve = bd.jump_curve(is_group, doy)
    assert curve[0] > 0.5            # разрез на doy=1: январь vs декабрь
    assert abs(curve[182]) < 0.05    # середина года спокойна


def _daily_sample(rng, logit_fn, per_day=400):
    doy = np.repeat(np.arange(1, 366), per_day)
    p = 1 / (1 + np.exp(-logit_fn(doy)))
    return rng.random(doy.size) < p, doy


def test_local_jump_ignores_smooth_seasonal_slope():
    """Плавная сезонная волна без разрыва: разность окон видит «ступеньку»,
    модель скачка — нет."""
    rng = np.random.default_rng(3)
    g, doy = _daily_sample(rng, lambda t: -2 + 0.3 * np.sin(2 * np.pi * t / 365))
    r = bd.local_jump(g, doy, 91)  # самый крутой участок синусоиды
    assert r["jump_ci_lo"] < 1 < r["jump_ci_hi"]


def test_local_jump_detects_real_step():
    rng = np.random.default_rng(4)
    g, doy = _daily_sample(rng, lambda t: -2 + 0.2 * (t >= 200), per_day=4000)
    r = bd.local_jump(g, doy, 200)
    assert 1 < r["jump_ci_lo"] < np.exp(0.2) < r["jump_ci_hi"]


def test_local_jump_quadratic_matches_linear_on_linear_data():
    rng = np.random.default_rng(7)
    g, doy = _daily_sample(rng, lambda t: -2 + 0.002 * t + 0.15 * (t >= 150), per_day=4000)
    lin = bd.local_jump(g, doy, 150, bw=30, degree=1)
    quad = bd.local_jump(g, doy, 150, bw=30, degree=2)
    assert quad["jump_ci_lo"] < np.exp(0.15) < quad["jump_ci_hi"]
    assert quad["jump_ci_hi"] - quad["jump_ci_lo"] > lin["jump_ci_hi"] - lin["jump_ci_lo"]


def test_robust_verdict():
    assert bd.robust_verdict(["null_confirmed"] * 6) == "null_confirmed"
    assert bd.robust_verdict(["effect"] * 6) == "effect"
    assert bd.robust_verdict(["null_confirmed"] * 5 + ["underpowered"]) == "spec_sensitive"
