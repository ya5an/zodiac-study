"""Таксономия профессий: P106 QID -> категория Pantheon (PREREGISTRATION §4).

Метод:
1. Join наших людей с Pantheon 2020 (88.9K человек, wd_id + curated occupation).
2. Для каждого P106 QID — голосование Pantheon-профессиями его носителей;
   маппинг присваивается при >= MIN_VOTES голосов и >= MAJORITY доле большинства.
3. Дополнение: ручной маппинг data/manual_occupation_map.csv (для частотных QID,
   не покрытых голосованием; требование протокола: все QID с частотой > 1000 замаплены).
   Исключение (пустой domain в ручной таблице): статусные и переписные «занятия»
   (pensioner, student, housewife, laborer, французские INSEE-категории Q97768xxx и т.п.)
   сознательно не маппятся — это не профессии; их носители без других P106 не категоризуются.
4. Pantheon occupation -> domain (8 доменов) по встроенной таблице.

Выход:
- data/processed/occupation_taxonomy.csv: qid, label, n_people, pantheon_occupation,
  domain, map_source
- data/processed/dataset_categorized.parquet: dataset.parquet + category_all (все
  домены через |), category_primary (самая редкая в выборке — «наиболее информативная»),
  n_categories
"""

import bz2
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

MIN_VOTES = 20
PLURALITY = 0.5

# Pantheon 2.0: occupation -> domain (публичная таксономия pantheon.world)
OCC_TO_DOMAIN = {
    # ARTS
    "ACTOR": "ARTS", "COMEDIAN": "ARTS", "COMIC ARTIST": "ARTS", "COMPOSER": "ARTS",
    "CONDUCTOR": "ARTS", "DANCER": "ARTS", "DESIGNER": "ARTS", "FASHION DESIGNER": "ARTS",
    "FILM DIRECTOR": "ARTS", "MAGICIAN": "ARTS", "MUSICIAN": "ARTS", "PAINTER": "ARTS",
    "PHOTOGRAPHER": "ARTS", "SCULPTOR": "ARTS", "SINGER": "ARTS", "ARCHITECT": "ARTS",
    "GAME DESIGNER": "ARTS", "ARTIST": "ARTS",
    # HUMANITIES
    "HISTORIAN": "HUMANITIES", "JOURNALIST": "HUMANITIES", "LINGUIST": "HUMANITIES",
    "PHILOSOPHER": "HUMANITIES", "WRITER": "HUMANITIES", "CRITIC": "HUMANITIES",
    # INSTITUTIONS
    "POLITICIAN": "INSTITUTIONS", "DIPLOMAT": "INSTITUTIONS", "JUDGE": "INSTITUTIONS",
    "MILITARY PERSONNEL": "INSTITUTIONS", "NOBLEMAN": "INSTITUTIONS",
    "POLITICAL SCIENTIST": "INSTITUTIONS", "PUBLIC WORKER": "INSTITUTIONS",
    "RELIGIOUS FIGURE": "INSTITUTIONS", "SOCIAL ACTIVIST": "INSTITUTIONS",
    "LAWYER": "INSTITUTIONS",
    # SCIENCE & TECHNOLOGY
    "ASTRONOMER": "SCIENCE & TECHNOLOGY", "BIOLOGIST": "SCIENCE & TECHNOLOGY",
    "CHEMIST": "SCIENCE & TECHNOLOGY", "COMPUTER SCIENTIST": "SCIENCE & TECHNOLOGY",
    "ENGINEER": "SCIENCE & TECHNOLOGY", "GEOLOGIST": "SCIENCE & TECHNOLOGY",
    "INVENTOR": "SCIENCE & TECHNOLOGY", "MATHEMATICIAN": "SCIENCE & TECHNOLOGY",
    "PHYSICIAN": "SCIENCE & TECHNOLOGY", "PHYSICIST": "SCIENCE & TECHNOLOGY",
    "PSYCHOLOGIST": "SCIENCE & TECHNOLOGY", "ECONOMIST": "SCIENCE & TECHNOLOGY",
    "ANTHROPOLOGIST": "SCIENCE & TECHNOLOGY", "ARCHAEOLOGIST": "SCIENCE & TECHNOLOGY",
    "SOCIOLOGIST": "SCIENCE & TECHNOLOGY", "STATISTICIAN": "SCIENCE & TECHNOLOGY",
    "NURSE": "SCIENCE & TECHNOLOGY", "BIOGRAPHER": "HUMANITIES",
    # BUSINESS & LAW
    "BUSINESSPERSON": "BUSINESS & LAW",
    # EXPLORATION
    "ASTRONAUT": "EXPLORATION", "EXPLORER": "EXPLORATION", "PILOT": "EXPLORATION",
    # PUBLIC FIGURE
    "CELEBRITY": "PUBLIC FIGURE", "CHEF": "PUBLIC FIGURE", "MODEL": "PUBLIC FIGURE",
    "YOUTUBER": "PUBLIC FIGURE",
    "GEOGRAPHER": "SCIENCE & TECHNOLOGY", "PRODUCER": "ARTS",
    "PORNOGRAPHIC ACTOR": "PUBLIC FIGURE", "PRESENTER": "PUBLIC FIGURE",
    "SOCIALITE": "PUBLIC FIGURE", "EXTREMIST": "PUBLIC FIGURE", "PIRATE": "PUBLIC FIGURE",
    "MAFIOSO": "PUBLIC FIGURE", "MURDERER": "PUBLIC FIGURE", "MOUNTAINEER": "SPORTS",
    # SPORTS
    "AMERICAN FOOTBALL PLAYER": "SPORTS", "ATHLETE": "SPORTS", "BASEBALL PLAYER": "SPORTS",
    "BASKETBALL PLAYER": "SPORTS", "BOXER": "SPORTS", "CHESS PLAYER": "SPORTS",
    "COACH": "SPORTS", "CRICKETER": "SPORTS", "CYCLIST": "SPORTS",
    "GOLFER": "SPORTS", "HANDBALL PLAYER": "SPORTS", "HOCKEY PLAYER": "SPORTS",
    "MARTIAL ARTS": "SPORTS", "RACING DRIVER": "SPORTS", "REFEREE": "SPORTS",
    "RUGBY PLAYER": "SPORTS", "SKATER": "SPORTS", "SKIER": "SPORTS",
    "SOCCER PLAYER": "SPORTS", "SWIMMER": "SPORTS", "TENNIS PLAYER": "SPORTS",
    "VOLLEYBALL PLAYER": "SPORTS", "WRESTLER": "SPORTS", "GYMNAST": "SPORTS",
    "BADMINTON PLAYER": "SPORTS", "FENCER": "SPORTS", "TABLE TENNIS PLAYER": "SPORTS",
    "SNOOKER": "SPORTS", "ROWER": "SPORTS", "WEIGHTLIFTER": "SPORTS",
    "TRACK AND FIELD ATHLETE": "SPORTS", "BIATHLETE": "SPORTS", "CURLER": "SPORTS",
}


def build_qid_mapping(dataset: pd.DataFrame) -> pd.DataFrame:
    pantheon = pd.read_csv(
        bz2.open(RAW / "pantheon_person_2020.csv.bz2"),
        usecols=["wd_id", "occupation"], dtype=str).dropna()
    pantheon = pantheon.set_index("wd_id")["occupation"]

    votes: dict[str, Counter] = {}
    freq: Counter = Counter()
    for person, occs in zip(dataset["person"], dataset["occupations"]):
        if not occs:
            continue
        qids = occs.split("|")
        freq.update(qids)
        pocc = pantheon.get(person)
        if pocc is None or isinstance(pocc, pd.Series):
            continue
        for q in qids:
            votes.setdefault(q, Counter())[pocc] += 1

    labels = pd.read_parquet(RAW / "occupation_labels.parquet").set_index("occ")["label"]
    vocab = set(pantheon.unique())
    rows = []
    for qid, n in freq.most_common():
        label = str(labels.get(qid, "") or "")
        occ, source = None, "unmapped"
        # 1) точное совпадение метки со словарём Pantheon (writer -> WRITER)
        if label.upper() in vocab:
            occ, source = label.upper(), "label_match"
        else:
            # 2) плюралистическое голосование Pantheon-профессиями носителей
            v = votes.get(qid)
            if v:
                top, top_n = v.most_common(1)[0]
                if sum(v.values()) >= MIN_VOTES and top_n / sum(v.values()) >= PLURALITY:
                    occ, source = top, "pantheon_vote"
        rows.append({"qid": qid, "label": label, "n_people": n,
                     "pantheon_occupation": occ, "map_source": source})
    tax = pd.DataFrame(rows)

    tax["domain"] = tax["pantheon_occupation"].map(OCC_TO_DOMAIN)

    # ручной маппинг (qid,label,domain[,pantheon_occupation]) — только для непокрытых
    manual_path = ROOT / "data" / "manual_occupation_map.csv"
    if manual_path.exists():
        manual = pd.read_csv(manual_path, dtype=str).drop_duplicates("qid").set_index("qid")
        m = tax["qid"].isin(manual.index) & tax["domain"].isna()
        tax.loc[m, "domain"] = tax.loc[m, "qid"].map(manual["domain"])
        if "pantheon_occupation" in manual.columns:
            tax.loc[m, "pantheon_occupation"] = tax.loc[m, "pantheon_occupation"].fillna(
                tax.loc[m, "qid"].map(manual["pantheon_occupation"]))
        tax.loc[m & tax["domain"].notna(), "map_source"] = "manual"
    unmapped_domain = tax["pantheon_occupation"].notna() & tax["domain"].isna()
    if unmapped_domain.any():
        print("ВНИМАНИЕ: occupation без домена:",
              tax.loc[unmapped_domain, "pantheon_occupation"].unique().tolist())
    return tax


def categorize_persons(dataset: pd.DataFrame, tax: pd.DataFrame) -> pd.DataFrame:
    qid_to_domain = tax.dropna(subset=["domain"]).set_index("qid")["domain"]
    domain_freq: Counter = Counter()
    person_domains = []
    for occs in dataset["occupations"]:
        ds = sorted({qid_to_domain[q] for q in occs.split("|")
                     if q in qid_to_domain.index}) if occs else []
        person_domains.append(ds)
        domain_freq.update(set(ds))
    # primary = самая редкая категория в выборке («наиболее информативная»)
    dataset = dataset.copy()
    dataset["category_all"] = ["|".join(d) for d in person_domains]
    dataset["n_categories"] = [len(d) for d in person_domains]
    dataset["category_primary"] = [
        min(d, key=lambda x: domain_freq[x]) if d else None for d in person_domains]
    return dataset


def main() -> None:
    dataset = pd.read_parquet(PROCESSED / "dataset.parquet")
    tax = build_qid_mapping(dataset)
    tax.to_csv(PROCESSED / "occupation_taxonomy.csv", index=False)

    mapped_people = tax[tax["domain"].notna()]["n_people"].sum()
    total_mentions = tax["n_people"].sum()
    print(f"QID всего: {len(tax)}; замаплено: {(tax['domain'].notna()).sum()}")
    print(f"покрытие упоминаний P106: {mapped_people / total_mentions:.1%}")
    big_unmapped = tax[(tax["n_people"] > 1000) & tax["domain"].isna()]
    print(f"QID с частотой >1000 без маппинга: {len(big_unmapped)}")
    if len(big_unmapped):
        print(big_unmapped.head(40).to_string(index=False))

    dataset = categorize_persons(dataset, tax)
    print(dataset["category_primary"].value_counts(dropna=False).to_string())
    dataset.to_parquet(PROCESSED / "dataset_categorized.parquet", index=False)
    print("сохранено:", PROCESSED / "dataset_categorized.parquet")


if __name__ == "__main__":
    main()
