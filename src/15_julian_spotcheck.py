"""Выборочная проверка юлианского загрязнения (PREREGISTRATION §3.6).

Риск: даты, введённые в Wikidata с calendarModel=Gregorian, но фактически
юлианские (из старых источников) — для рождённых в России/СССР до 1918,
Греции до 1923, Сербии до 1919, Болгарии до 1916.

Метод: случайная выборка людей из рисковых когорт с calendarModel=Gregorian,
у которых есть статья в en/ru Википедии; из викитекста статьи извлекаются
даты рождения; сравнение с нашей датой:
  ok            — наша дата встречается в статье (совпадение);
  julian_suspect — в статье есть наша дата +13/+12 дней, а самой её нет
                   (наша дата — юлианская, мислейбл под григорианским);
  mismatch      — статья содержит другие даты;
  unparsed      — дату из статьи извлечь не удалось (не считается в error rate).

Порог пререга: error rate (julian_suspect + mismatch среди распознанных) > 5%
=> исключение когорты из основного анализа (реализовано как сенситивити S4
в src/13_sensitivity.py).

Выход: results/tables/julian_spotcheck.csv + сводка в stdout.
"""

import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis_prep import country_iso3_map, julian_risk_mask, resolve_country

UA = "zodiac-research-bot (asan3demir@gmail.com)"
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


def get_wikitext(host: str, title: str, session: requests.Session) -> tuple[str, int | None]:
    r = session.get(f"https://{host}/w/api.php", params={
        "action": "query", "format": "json", "formatversion": 2, "prop": "revisions",
        "rvprop": "ids|content", "rvslots": "main", "redirects": 1, "titles": title}, timeout=30)
    r.raise_for_status()
    page = r.json()["query"]["pages"][0]
    if "missing" in page:
        return "", None
    rev = page["revisions"][0]
    return rev["slots"]["main"]["content"], rev["revid"]


def extract_dates(text: str) -> set[tuple[int, int, int]]:
    """Все даты вида (y, m, d), упомянутые в первых 4000 символах викитекста."""
    head = text[:4000]
    out = set()
    # {{Birth date|1907|1|12|...}}, {{Дата рождения|12|1|1907|...}}
    for m in re.finditer(r"[Bb]irth[ _]date(?:\s+and\s+age)?\s*\|(?:df=y(?:es)?\|)?"
                         r"(\d{4})\|(\d{1,2})\|(\d{1,2})", head):
        out.add((int(m[1]), int(m[2]), int(m[3])))
    for m in re.finditer(r"[Дд]ата рождения\s*\|(\d{1,2})\|(\d{1,2})\|(\d{4})", head):
        out.add((int(m[3]), int(m[2]), int(m[1])))
    # текстовые: "12 January 1907" / "12 января 1907"
    for m in re.finditer(r"(\d{1,2})\s+([A-Z][a-z]+)\s+(\d{4})", head):
        mm = MONTHS_EN.get(m[2])
        if mm:
            out.add((int(m[3]), mm, int(m[1])))
    for m in re.finditer(r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})", head):
        mm = MONTHS_RU.get(m[2])
        if mm:
            out.add((int(m[3]), mm, int(m[1])))
    # Двойная запись одного месяца: «4 (17) March 1910» или «4 (17) марта 1910».
    # Число перед закрывающей скобкой — дата нового стиля.
    for m in re.finditer(r"\b\d{1,2}\s*\(\s*(\d{1,2})\s*\)\s+([^\W\d_]+)\s+(\d{4})", head):
        month = MONTHS_EN.get(m[2]) or MONTHS_RU.get(m[2])
        if month:
            out.add((int(m[3]), month, int(m[1])))
    return out


def classify(y: int, m: int, d: int, found: set) -> str:
    if not found:
        return "unparsed"
    ours = date(y, m, d)
    if (y, m, d) in found:
        return "ok"
    shifted = {(t, delta) for delta in (12, 13)
               for t in [ours + timedelta(days=delta)]}
    for t, delta in shifted:
        if (t.year, t.month, t.day) in found:
            return "julian_suspect"
    # даты рождения среди найденных в тот же год +- 1?
    near = {f for f in found if abs(f[0] - y) <= 1}
    return "mismatch" if near else "unparsed"


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/dataset.parquet", use_threads=False, pre_buffer=False,
                         filters=[("year", "<", 1923), ("was_julian", "=", False)],
                         columns=["person", "name", "birth_country", "country_source", "year",
                                  "month", "day", "was_julian", "sitelinks"])
    df["iso3"] = resolve_country(df, country_iso3_map())

    pool = df[julian_risk_mask(df) & ~df["was_julian"]]
    print(f"рисковый пул (до перехода, calendarModel=Gregorian): {len(pool)}")
    # взвешивание к известным (sitelinks>=3): статья точно есть
    pool = pool[pool["sitelinks"] >= 3]
    sample = pool.sample(min(N_SAMPLE, len(pool)), random_state=SEED)

    session = requests.Session()
    session.headers["User-Agent"] = UA
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    rows = []
    for _, r in sample.iterrows():
        verdict, wiki_ref, revision = "no_article", "", None
        try:
            sl = get_sitelink(r["person"], session)
            if sl:
                text, revision = get_wikitext(*sl, session)
                found = extract_dates(text)
                verdict = classify(r["year"], r["month"], r["day"], found)
                wiki_ref = f"{sl[0]}/{sl[1]}"
        except Exception as e:
            verdict = f"error:{e.__class__.__name__}"
        rows.append({"person": r["person"], "name": r["name"], "iso3": r["iso3"],
                     "birth_country": r["birth_country"],
                     "date": f"{r['year']}-{r['month']:02d}-{r['day']:02d}",
                     "article": wiki_ref, "revision": revision, "verdict": verdict})
        print(rows[-1]["person"], rows[-1]["date"], verdict, flush=True)
        time.sleep(0.3)

    out = pd.DataFrame(rows)
    out["revision"] = out["revision"].astype("Int64")
    out.to_csv(ROOT / "results" / "tables" / "julian_spotcheck.csv", index=False)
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
