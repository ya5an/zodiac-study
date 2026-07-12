"""Общие утилиты: маппинг даты в знак зодиака, конвертация юлианских дат."""

from convertdate import julian

# Тропические западные границы знаков, зафиксированы в PREREGISTRATION.md §4.
# Формат: (месяц, день начала) — знак начинается в этот день включительно.
SIGN_BOUNDARIES = [
    (1, 20, "Aquarius"),
    (2, 19, "Pisces"),
    (3, 21, "Aries"),
    (4, 20, "Taurus"),
    (5, 21, "Gemini"),
    (6, 21, "Cancer"),
    (7, 23, "Leo"),
    (8, 23, "Virgo"),
    (9, 23, "Libra"),
    (10, 23, "Scorpio"),
    (11, 22, "Sagittarius"),
    (12, 22, "Capricorn"),
]

SIGNS = [s for _, _, s in SIGN_BOUNDARIES]


def date_to_sign(month: int, day: int) -> str:
    """Тропический знак зодиака по месяцу и дню (григорианский календарь)."""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        raise ValueError(f"invalid date: month={month} day={day}")
    result = "Capricorn"  # до 20 января — Козерог
    for m, d, sign in SIGN_BOUNDARIES:
        if (month, day) >= (m, d):
            result = sign
    return result


def julian_to_gregorian(year: int, month: int, day: int) -> tuple[int, int, int]:
    """Конвертация юлианской даты в григорианскую.

    ВНИМАНИЕ: не применять к литералам timeValue из RDF/QLever — они уже
    нормализованы в пролептический григорианский календарь (двойная конверсия
    была багом, исправлена 2026-07-12). Функция оставлена для проверок данных,
    введённых как юлианские (например, сверка со значениями из Wikidata API).
    """
    return julian.to_gregorian(year, month, day)
