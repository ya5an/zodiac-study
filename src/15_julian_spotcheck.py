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

UA = "zodiac-research-bot (asan3demir@gmail.com)"
N_SAMPLE = 80
SEED = 20260712

RISK = {
    **{c: 1918 for c in ("RUS UKR BLR ARM AZE GEO KAZ KGZ TJK TKM UZB MDA "
                         "LVA LTU EST").split()},
    "GRC": 1923, "SRB": 1919, "BGR": 1916,
}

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
    sl = r.json().get("entities", {}).get(qid, {}).get("sitelinks", {})
    for wiki, host in (("enwiki", "en.wikipedia.org"), ("ruwiki", "ru.wikipedia.org")):
        if wiki in sl:
            return host, sl[wiki]["title"]
    return None


def get_wikitext(host: str, title: str, session: requests.Session) -> str:
    r = session.get(f"https://{host}/w/index.php",
                    params={"title": title, "action": "raw"}, timeout=30)
    return r.text if r.ok else ""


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
    df = pd.read_parquet(ROOT / "data" / "processed" / "dataset.parquet")
    iso = pd.read_parquet(ROOT / "data" / "reference" / "country_iso3.parquet")
    qid_iso3 = iso.drop_duplicates("country").set_index("country")["iso3"]
    df["iso3"] = df["birth_country"].map(qid_iso3)

    risk_cut = df["iso3"].map(RISK)
    pool = df[risk_cut.notna() & (df["year"] < risk_cut) & ~df["was_julian"]]
    print(f"рисковый пул (до перехода, calendarModel=Gregorian): {len(pool)}")
    # взвешивание к известным (sitelinks>=3): статья точно есть
    pool = pool[pool["sitelinks"] >= 3]
    sample = pool.sample(min(N_SAMPLE, len(pool)), random_state=SEED)

    session = requests.Session()
    session.headers["User-Agent"] = UA
    rows = []
    for _, r in sample.iterrows():
        verdict, wiki_ref = "no_article", ""
        try:
            sl = get_sitelink(r["person"], session)
            if sl:
                text = get_wikitext(*sl, session)
                found = extract_dates(text)
                verdict = classify(r["year"], r["month"], r["day"], found)
                wiki_ref = f"{sl[0]}/{sl[1]}"
        except Exception as e:
            verdict = f"error:{e.__class__.__name__}"
        rows.append({"person": r["person"], "name": r["name"], "iso3": r["iso3"],
                     "date": f"{r['year']}-{r['month']:02d}-{r['day']:02d}",
                     "article": wiki_ref, "verdict": verdict})
        print(rows[-1]["person"], rows[-1]["date"], verdict, flush=True)
        time.sleep(0.3)

    out = pd.DataFrame(rows)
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
