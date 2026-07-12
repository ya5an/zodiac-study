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
