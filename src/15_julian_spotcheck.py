"""Выборочная проверка юлианского загрязнения (PREREGISTRATION §3.6).

Риск: даты, введённые в Wikidata с calendarModel=Gregorian, но фактически
юлианские (из старых источников) — для рождённых в России/СССР до 1918,
Греции до 1923, Сербии до 1919, Болгарии до 1916.

Метод: случайная выборка людей из рисковых когорт с calendarModel=Gregorian,
у которых есть статья в en/ru Википедии; из викитекста статьи извлекаются
даты рождения; сравнение с нашей датой:
  ok            — извлечённая дата рождения совпадает с нашей;
  julian_suspect — в статье есть наша дата +13/+12 дней, а самой её нет
                   (наша дата — юлианская, мислейбл под григорианским);
  mismatch      — извлечённая дата рождения отличается от нашей;
  unparsed      — дату из статьи извлечь не удалось (не считается в error rate).

Порог пререга: error rate (julian_suspect + mismatch среди распознанных) > 5%
=> исключение когорты из основного анализа (реализовано как сенситивити S4
в src/13_sensitivity.py).

Выход: results/tables/julian_spotcheck.csv + сводка в stdout.
"""

import argparse
import html
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import country_iso3_map, julian_risk_mask, resolve_country

UA = "zodiac-research-bot (https://github.com/ya5an/zodiac-study)"
N_SAMPLE = 80
SEED = 20260712

MONTHS_EN = {m: i + 1 for i, m in enumerate(
    "January February March April May June July August September October "
    "November December".split())}
MONTHS_RU = {m: i + 1 for i, m in enumerate(
    "января февраля марта апреля мая июня июля августа сентября октября "
    "ноября декабря".split())}


def get_sitelink(qid: str, session: requests.Session) -> tuple[str, str] | None:
    r = session.get("https://www.wikidata.org/w/api.php", params={
        "action": "wbgetentities", "ids": qid, "props": "sitelinks",
        "sitefilter": "enwiki|ruwiki", "format": "json"}, timeout=30)
    r.raise_for_status()
    sl = r.json().get("entities", {}).get(qid, {}).get("sitelinks", {})
    for wiki, host in (("enwiki", "en.wikipedia.org"), ("ruwiki", "ru.wikipedia.org")):
        if wiki in sl:
            return host, sl[wiki]["title"]
    return None


def get_wikitext(host: str, title: str, session: requests.Session,
                 revision: int | None = None) -> tuple[str, int | None]:
    selector = {"revids": revision} if revision is not None else {"redirects": 1, "titles": title}
    r = session.get(f"https://{host}/w/api.php", params={
        "action": "query", "format": "json", "formatversion": 2, "prop": "revisions",
        "rvprop": "ids|content", "rvslots": "main", **selector}, timeout=30)
    r.raise_for_status()
    page = r.json()["query"]["pages"][0]
    if "missing" in page:
        return "", None
    rev = page["revisions"][0]
    return rev["slots"]["main"]["content"], rev["revid"]


MONTH = "|".join((*MONTHS_EN, *MONTHS_RU))
MONTH_NUMBERS = {k.lower(): v for k, v in (MONTHS_EN | MONTHS_RU).items()}


def birth_dates(value: str, *, numeric: bool = False) -> tuple[set, set]:
    """Обычные даты и явно указанные даты нового стиля из одного контекста рождения."""
    dates, new_style = set(), set()

    def add(target, year, month, day):
        month = MONTH_NUMBERS.get(month.lower(), month)
        try:
            dt = date(int(year), int(month), int(day))
        except ValueError:
            return
        target.add((dt.year, dt.month, dt.day))

    for m in re.finditer(r"{{\s*(?:СС2?|OldStyleDate2?)\s*\|\s*(\d{1,2})\s*\|\s*("
                         + MONTH + r")\s*\|\s*(\d{4})\b", value, re.I):
        add(new_style, m[3], m[2], m[1])
    for m in re.finditer(r"\b(\d{1,2})\s*\(\s*(\d{1,2})\s*\)\s+("
                         + MONTH + r")\s+(\d{4})\b", value, re.I):
        days = sorted((int(m[1]), int(m[2])))
        if days[1] - days[0] in (12, 13):
            add(new_style, m[4], m[3], str(days[1]))
    for m in re.finditer(r"{{\s*birth[ _]date(?: and age)?\s*\|\s*(?:df=y(?:es)?\s*\|\s*)?"
                         r"(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})\b", value, re.I):
        add(dates, m[1], m[2], m[3])
    for m in re.finditer(r"{{\s*(?:дата\s*рождения|ДР)\s*\|\s*(\d{1,2})\s*\|\s*"
                         r"(\d{1,2})\s*\|\s*(\d{4})\b", value, re.I):
        add(dates, m[3], m[2], m[1])
    if numeric:
        m = re.match(r"\s*(\d{1,2})\.(\d{1,2})\.(\d{4})\b", value)
        if m:
            add(dates, m[3], m[2], m[1])
    for m in re.finditer(r"\b(\d{1,2})\s+(" + MONTH + r")\s+(\d{4})\b", value, re.I):
        add(dates, m[3], m[2], m[1])
    for m in re.finditer(r"\b(" + "|".join(MONTHS_EN) + r")\s+(\d{1,2}),\s*(\d{4})\b", value, re.I):
        add(dates, m[3], m[1], m[2])
    return dates, new_style


def extract_dates(text: str) -> set[tuple[int, int, int]]:
    """Дата из карточки, начала биографии или фразы о рождении. Двойные даты — по новому стилю."""
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->|<ref\b[^>]*?/>|<ref\b[^>]*>.*?</ref\s*>", "", text, flags=re.S | re.I)
    text = re.sub(r"\[\[(?:[^\[\]\n]*?\|)?([^\[\]\n]+)\]\]", r"\1", text)
    # ЮГК маркирует дату, для которой в самой статье не определён календарь.
    text = re.sub(r"{{ЮГК\|[^{}]*}}", "", text, flags=re.I)
    if "\n" not in text.strip() and re.match(r"^\s*(?:\d{1,2}\b|" + "|".join(MONTHS_EN) + r"\b)", text, re.I):
        dates, modern = birth_dates(text)
        return modern or dates
    fields, prose, modern = set(), set(), set()
    saw_lead = False
    saw_birth_sentence = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("==") and not re.search(
                r"биограф|детство|ранние годы|biography|early life", line, re.I):
            break
        field = re.match(r"\s*\|\s*(?:birth[ _]date|дата[ _]рождения)\s*=\s*(.*)", line, re.I)
        if field:
            dates, explicit = birth_dates(field[1], numeric=True)
            fields.update(dates)
        else:
            born = re.search(r"\b(?:родился|родилась|was born)\b", line, re.I)
            if born and not saw_birth_sentence:
                saw_birth_sentence = True
                line = line[born.end():].split(".", 1)[0]
            elif line.startswith("'''") and not saw_lead:
                saw_lead = True
            elif not line.lower().startswith("{{birth date"):
                continue
            # Во вводном абзаце после тире обычно идут дата смерти и сведения о карьере.
            # Тире также встречается в пояснениях к имени до года рождения.
            year = re.search(r"\b\d{4}\b", line)
            if not year:
                continue
            clause = line[:year.end()] + re.split(r"[–—]|{{dash}}|\s-\s", line[year.end():], maxsplit=1)[0]
            dates, explicit = birth_dates(clause)
            prose.update(dates)
        modern.update(explicit)
    return modern or fields or prose


def classify(y: int, m: int, d: int, found: set) -> str:
    if not found:
        return "unparsed"
    ours = date(y, m, d)
    if (y, m, d) in found:
        return "ok"
    for delta in (12, 13):
        shifted = ours + timedelta(days=delta)
        if (shifted.year, shifted.month, shifted.day) in found:
            return "julian_suspect"
    return "mismatch"


def draw_sample() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data/processed/dataset.parquet", use_threads=False, pre_buffer=False,
                         filters=[("year", "<", 1923), ("was_julian", "=", False)],
                         columns=["person", "name", "birth_country", "country_source", "year",
                                  "month", "day", "was_julian", "sitelinks"])
    df["iso3"] = resolve_country(df, country_iso3_map())

    pool = df[julian_risk_mask(df) & ~df["was_julian"]]
    print(f"рисковый пул (до перехода, calendarModel=Gregorian): {len(pool)}")
    # взвешивание к известным (sitelinks>=3): статья точно есть
    pool = pool[pool["sitelinks"] >= 3]
    return pool.sample(min(N_SAMPLE, len(pool)), random_state=SEED)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true",
                        help="повторить сверку той же выборки по закреплённым ревизиям")
    replay = parser.parse_args().replay
    path = ROOT / "results/tables/julian_spotcheck.csv"
    session = requests.Session()
    session.headers["User-Agent"] = UA
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    if replay:
        out = pd.read_csv(path, dtype={"revision": "Int64"}, keep_default_na=False,
                          na_values={"revision": [""]})
    else:
        rows = []
        for _, r in draw_sample().iterrows():
            link = get_sitelink(r["person"], session)
            time.sleep(0.3)
            rows.append({"person": r["person"], "name": r["name"], "iso3": r["iso3"],
                         "birth_country": r["birth_country"],
                         "date": f"{r['year']}-{r['month']:02d}-{r['day']:02d}",
                         "article": "/".join(link) if link else "", "revision": None,
                         "verdict": "no_article"})
        out = pd.DataFrame(rows, columns=["person", "name", "iso3", "birth_country",
                                          "date", "article", "revision", "verdict"])
    for i, r in out.iterrows():
        if not r["article"]:
            continue
        host, title = r["article"].split("/", 1)
        if replay and pd.isna(r["revision"]):
            raise ValueError(f"Не указана ревизия статьи для {r['person']}")
        pinned = int(r["revision"]) if replay else None
        text, revision = get_wikitext(host, title, session, pinned)
        if not replay and revision is None:
            out.at[i, "article"] = ""
            continue
        if replay and revision != pinned:
            raise ValueError(f"Недоступна ревизия статьи для {r['person']}")
        born = date.fromisoformat(r["date"])
        verdict = classify(born.year, born.month, born.day, extract_dates(text))
        out.loc[i, ["revision", "verdict"]] = [revision, verdict]
        time.sleep(0.3)
    out["revision"] = out["revision"].astype("Int64")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        out.to_csv(tmp, index=False)
        tmp.replace(path)
    counts = out["verdict"].value_counts()
    print(counts.to_string())
    resolved = counts.get("ok", 0) + counts.get("julian_suspect", 0) + \
        counts.get("mismatch", 0)
    if resolved:
        err = (counts.get("julian_suspect", 0) + counts.get("mismatch", 0)) / resolved
        print(f"error rate среди распознанных ({resolved}): {err:.1%} "
              f"(порог пререга 5%)")


if __name__ == "__main__":
    main()
