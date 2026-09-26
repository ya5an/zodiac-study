import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils import SIGNS, date_to_sign, julian_to_gregorian

# Границы из PREREGISTRATION.md §4: (первый день знака, последний день знака)
BOUNDS = [
    ("Aquarius", (1, 20), (2, 18)),
    ("Pisces", (2, 19), (3, 20)),
    ("Aries", (3, 21), (4, 19)),
    ("Taurus", (4, 20), (5, 20)),
    ("Gemini", (5, 21), (6, 20)),
    ("Cancer", (6, 21), (7, 22)),
    ("Leo", (7, 23), (8, 22)),
    ("Virgo", (8, 23), (9, 22)),
    ("Libra", (9, 23), (10, 22)),
    ("Scorpio", (10, 23), (11, 21)),
    ("Sagittarius", (11, 22), (12, 21)),
    ("Capricorn", (12, 22), (1, 19)),
]


@pytest.mark.parametrize("sign,first,last", BOUNDS)
def test_first_day(sign, first, last):
    assert date_to_sign(*first) == sign


@pytest.mark.parametrize("sign,first,last", BOUNDS)
def test_last_day(sign, first, last):
    assert date_to_sign(*last) == sign


@pytest.mark.parametrize("sign,first,last", BOUNDS)
def test_day_before_first_is_previous_sign(sign, first, last):
    m, d = first
    prev_m, prev_d = (m, d - 1) if d > 1 else (m - 1 or 12, 31)
    prev_sign = date_to_sign(prev_m, prev_d)
    assert prev_sign != sign
    assert prev_sign in SIGNS


def test_feb_29():
    assert date_to_sign(2, 29) == "Pisces"


def test_full_year_coverage():
    """Каждый день года маппится ровно в один из 12 знаков."""
    import calendar

    counts = {}
    for m in range(1, 13):
        for d in range(1, calendar.monthrange(2000, m)[1] + 1):
            counts[date_to_sign(m, d)] = counts.get(date_to_sign(m, d), 0) + 1
    assert sum(counts.values()) == 366
    assert set(counts) == set(SIGNS)
    assert all(28 <= v <= 33 for v in counts.values())


def test_invalid_date_raises():
    with pytest.raises(ValueError):
        date_to_sign(13, 1)
    with pytest.raises(ValueError):
        date_to_sign(0, 10)


def test_julian_conversion_1900s():
    # 1 января 1918 юлианского = 14 января 1918 григорианского (разница 13 дней)
    assert julian_to_gregorian(1918, 1, 1) == (1918, 1, 14)
    # Октябрьская революция: 25 октября 1917 юл. = 7 ноября 1917 гр.
    assert julian_to_gregorian(1917, 10, 25) == (1917, 11, 7)


def test_country_maps_realm_rule():
    """Страна сопоставляется всегда; королевство — только для прокси по
    гражданству (ревью 2026-09-26: Гренландия/Фареры/Кюрасао не входят в
    сезонный контроль DNK/NLD). Исторические государства не сопоставляются."""
    import pandas as pd
    from analysis_prep import country_continent_map, country_iso3_map, resolve_country
    iso, cont = country_iso3_map(), country_continent_map()
    df = pd.DataFrame({
        "birth_country": ["Q55", "Q35", "Q29999", "Q29999", "Q756617", "Q756617", "Q34266"],
        "country_source": ["place_of_birth", "place_of_birth", "place_of_birth",
                           "citizenship_proxy", "place_of_birth", "citizenship_proxy",
                           "place_of_birth"]})
    got = resolve_country(df, iso)
    assert got.tolist()[:2] == ["NLD", "DNK"]
    assert pd.isna(got[2]) and got[3] == "NLD"
    assert pd.isna(got[4]) and got[5] == "DNK"
    assert pd.isna(got[6])  # Российская империя
    c = resolve_country(df, cont)
    assert c[0] == "Q46" and pd.isna(c[4]) and c[5] == "Q46"
    for historic in ("Q34266", "Q7318", "Q36704", "Q8680"):
        assert historic not in iso.index
    assert iso.index.is_unique and cont.index.is_unique
