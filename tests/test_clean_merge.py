"""Тесты грязной части пайплайна: dedupe, парсинг дат, детерминированный выбор QID.

Модуль 03_clean_merge.py импортируется через importlib (имя начинается с цифры).
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

cm = importlib.import_module("03_clean_merge")


def make_rows(rows):
    return pd.DataFrame(rows, columns=["person", "dob", "calendar", "rank"])


class TestDedupePersons:
    def test_preferred_rank_wins(self):
        df = make_rows([
            ("Q1", "1950-01-02T00:00:00Z", cm.GREGORIAN, "NormalRank"),
            ("Q1", "1950-03-04T00:00:00Z", cm.GREGORIAN, "PreferredRank"),
        ])
        out = cm.dedupe_persons(df)
        assert len(out) == 1
        assert out.iloc[0]["dob"] == "1950-03-04T00:00:00Z"

    def test_conflicting_equal_rank_excluded(self):
        df = make_rows([
            ("Q1", "1950-01-02T00:00:00Z", cm.GREGORIAN, "NormalRank"),
            ("Q1", "1950-03-04T00:00:00Z", cm.GREGORIAN, "NormalRank"),
            ("Q2", "1960-05-06T00:00:00Z", cm.GREGORIAN, "NormalRank"),
        ])
        out = cm.dedupe_persons(df)
        assert out["person"].tolist() == ["Q2"]

    def test_same_date_different_calendar_not_conflict(self):
        """Даты нормализованы в григорианский: разный calendarModel при одинаковой
        дате — не конфликт, was_julian агрегируется как any()."""
        df = make_rows([
            ("Q1", "1906-12-19T00:00:00Z", cm.JULIAN, "NormalRank"),
            ("Q1", "1906-12-19T00:00:00Z", cm.GREGORIAN, "NormalRank"),
        ])
        out = cm.dedupe_persons(df)
        assert len(out) == 1
        assert bool(out.iloc[0]["was_julian"]) is True

    def test_conflicting_preferred_dates_excluded(self):
        df = make_rows([
            ("Q1", "1950-01-02T00:00:00Z", cm.GREGORIAN, "PreferredRank"),
            ("Q1", "1950-03-04T00:00:00Z", cm.GREGORIAN, "PreferredRank"),
        ])
        assert len(cm.dedupe_persons(df)) == 0

    def test_deterministic_under_row_order(self):
        rows = [
            ("Q1", "1906-12-19T00:00:00Z", cm.JULIAN, "NormalRank"),
            ("Q1", "1906-12-19T00:00:00Z", cm.GREGORIAN, "NormalRank"),
        ]
        a = cm.dedupe_persons(make_rows(rows))
        b = cm.dedupe_persons(make_rows(rows[::-1]))
        assert a.iloc[0]["calendar"] == b.iloc[0]["calendar"]
        assert bool(a.iloc[0]["was_julian"]) == bool(b.iloc[0]["was_julian"]) is True


class TestParseDates:
    def test_no_julian_double_conversion(self):
        """Регресс двойной конверсии: юлианский calendarModel не сдвигает дату.
        Q765165 (Брежнев): RDF-литерал 1906-12-19 — уже григорианский."""
        df = make_rows([("Q765165", "1906-12-19T00:00:00Z", cm.JULIAN, "PreferredRank")])
        df["was_julian"] = True
        out = cm.parse_dates(df)
        assert (out.iloc[0]["year"], out.iloc[0]["month"], out.iloc[0]["day"]) \
            == (1906, 12, 19)

    def test_malformed_date_dropped(self):
        df = make_rows([("Q1", "not-a-date", cm.GREGORIAN, "NormalRank")])
        df["was_julian"] = False
        assert len(cm.parse_dates(df)) == 0


class TestMinQid:
    def test_single_value_passthrough(self):
        s = cm.min_qid_of(pd.Series(["Q42"]))
        assert s.tolist() == ["Q42"]

    def test_min_numeric_not_lexicographic(self):
        # лексикографически Q159 < Q99, численно 99 < 159
        s = cm.min_qid_of(pd.Series(["Q159|Q99"]))
        assert s.tolist() == ["Q99"]

    def test_order_independent(self):
        a = cm.min_qid_of(pd.Series(["Q7318|Q183"])).tolist()
        b = cm.min_qid_of(pd.Series(["Q183|Q7318"])).tolist()
        assert a == b == ["Q183"]

    def test_empty_is_nan(self):
        s = cm.min_qid_of(pd.Series(["", None]))
        assert s.isna().all()


class TestQidNum:
    def test_basic(self):
        s = cm.qid_num(pd.Series(["Q5", "Q1985786", "junk"]))
        assert s.tolist()[:2] == [5, 1985786]
        assert np.isnan(s.tolist()[2])
