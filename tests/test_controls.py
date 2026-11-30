"""Тесты сезонного контроля из 02_fetch_controls.py."""

import calendar
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

fc = importlib.import_module("02_fetch_controls")


def owid_rows(rates: dict[int, list[float]]) -> pd.DataFrame:
    return pd.DataFrame([{"Entity": "X", "Code": "XXX", "Year": y,
                          **dict(zip(fc.MONTHS, r))} for y, r in rates.items()])


def test_incomplete_year_excluded_not_renormalized():
    """Ревью 2026-09-18 №4: при постоянном суточном темпе и пропущенном январе
    доля февраля должна быть 28/365, а не 28/334. Неполный год исключается,
    полный год той же декады даёт правильные доли."""
    flat = [50.0] * 12
    missing_jan = [np.nan] + [50.0] * 11
    s = fc.build_seasonal(owid_rows({1917: flat, 1918: missing_jan}))
    feb = s[(s["decade"] == 1910) & (s["month"] == 2)].iloc[0]
    assert feb["share_of_year"] == pytest.approx(28 / 365, rel=1e-12)
    assert feb["n_years"] == 1


def test_implausible_shape_excluded():
    ramp = list(np.geomspace(30, 400, 12))  # как Belgium 1914/1918: max/min > 10
    japan_like = [60, 55, 50, 40, 35, 30, 30, 32, 45, 50, 55, 58]  # сильная, но реальная
    df = owid_rows({1914: ramp, 1915: japan_like})
    assert fc.valid_years(df).tolist() == [False, True]


def test_shares_sum_to_one_with_leap_years():
    s = fc.build_seasonal(owid_rows({1911: [50.0] * 12, 1912: [50.0] * 12}))
    assert s.groupby("decade")["share_of_year"].sum().iloc[0] == pytest.approx(1.0)
    feb = s[s["month"] == 2]["share_of_year"].iloc[0]
    days = sum(calendar.monthrange(1911, m)[1] for m in range(1, 13))
    assert feb == pytest.approx((28 / days + 29 / (days + 1)) / 2, rel=1e-12)


@pytest.mark.parametrize("invalid", ["missing_key", "no_valid_years"])
def test_failed_refresh_preserves_all_files(tmp_path, monkeypatch, invalid):
    from unittest.mock import Mock

    for directory in ("RAW", "REFERENCE", "PROCESSED"):
        path = tmp_path / directory
        path.mkdir()
        monkeypatch.setattr(fc, directory, path)
    files = [fc.RAW / "owid_births_monthly.csv", fc.REFERENCE / "owid_births_monthly.csv",
             fc.PROCESSED / "seasonal_births.parquet"]
    for path in files:
        path.write_bytes(b"previous snapshot")
    data = owid_rows({1910: [10] * 12})
    if invalid == "missing_key":
        data = data.drop(columns="Code")
    else:
        data["January"] = np.nan
    monkeypatch.setattr(fc.requests, "get", Mock(return_value=Mock(content=data.to_csv(index=False).encode())))
    with pytest.raises(ValueError):
        fc.update_controls(True)
    assert all(path.read_bytes() == b"previous snapshot" for path in files)


def test_refresh_rolls_back_on_publish_failure(tmp_path, monkeypatch):
    from unittest.mock import Mock

    for directory in ("RAW", "REFERENCE", "PROCESSED"):
        path = tmp_path / directory
        path.mkdir()
        monkeypatch.setattr(fc, directory, path)
    reference = fc.REFERENCE / "owid_births_monthly.csv"
    reference.write_bytes(b"previous reference")
    processed = fc.PROCESSED / "seasonal_births.parquet"
    processed.write_bytes(b"previous control")
    replace = Path.replace

    def fail_on_processed(source, target):
        if target == processed:
            raise OSError("test publish failure")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_on_processed)
    data = owid_rows({1910: [10] * 12}).to_csv(index=False).encode()
    monkeypatch.setattr(fc.requests, "get", Mock(return_value=Mock(content=data)))
    with pytest.raises(OSError, match="publish failure"):
        fc.update_controls(True)
    assert reference.read_bytes() == b"previous reference"
    assert processed.read_bytes() == b"previous control"
    assert not (fc.RAW / reference.name).exists()
